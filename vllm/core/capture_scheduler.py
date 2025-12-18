# Copyright 2024 Capture Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from vllm.capture_constant import CaptureConstant
from vllm.config import CacheConfig, SchedulerConfig, CaptureConfig
from vllm.core.scheduler import *
from vllm.core.capture_block_manager import *
from vllm.core.capture_bin_packer import *
from vllm.kvcontrol import *
from vllm.control import *


logger = init_logger(__name__)


class CaptureScheduler:
    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        cache_config: CacheConfig,
        capture_config: CaptureConfig,
    ):
        self.scheduler_config = scheduler_config
        self.cache_config = cache_config
        self.capture_config = capture_config

        self.block_manager = CaptureBlockSpaceManager(
            block_size=cache_config.block_size,
            num_gpu_kv_blocks=capture_config.num_gpu_kv_blocks,
            num_gpu_i_blocks=capture_config.num_gpu_act_blocks,
            num_host_kv_blocks=capture_config.num_host_kv_blocks,
            num_host_i_blocks=capture_config.num_host_act_blocks,
            large_block_size=capture_config.large_block_size,
        )

        # Sequence groups in the WAITING state.
        # Contain new prefill or preempted requests.
        self.waiting: deque[SequenceGroup] = deque()
        # Sequence groups in the RUNNING state.
        # Contain decode requests.
        self.running: deque[SequenceGroup] = deque()
        # Sequence groups in the SWAPPED state.
        # Contain decode requests that are swapped out.
        self.swapped: deque[SequenceGroup] = deque()

        # Time at previous scheduling step
        self.prev_time = 0.0
        # Did we schedule a prompt at previous step?
        self.prev_prompt = False
        # Latency of the last prompt step
        self.last_prompt_latency = 0.0

        # The following field is test-only. It is used to inject artificial
        # preemption.
        self.enable_artificial_preemption = ENABLE_ARTIFICIAL_PREEMPT
        self.artificial_preempt_cnt = (
            ARTIFICIAL_PREEMPTION_MAX_CNT if self.enable_artificial_preemption else 0
        )
        self.num_cumulative_preemption: int = 0

        # for sid management
        self.free_sids = [i for i in range(self.capture_config.max_num_requests)]

    @property
    def lora_enabled(self) -> bool:
        return False

    @property
    def num_decoding_tokens_per_seq(self) -> int:
        """The number of new tokens."""
        return 1

    def add_seq_group(self, seq_group: SequenceGroup) -> None:
        # Add sequence groups to the waiting queue.
        self.waiting.append(seq_group)

    def abort_seq_group(self, request_id: Union[str, Iterable[str]]) -> None:
        """Aborts a sequence group with the given ID.

        Check if the sequence group with the given ID
            is present in any of the state queue.
        If present, remove the sequence group from the state queue.
            Also, if any of the sequences in the sequence group is not finished,
                free the sequence with status `FINISHED_ABORTED`.
        Otherwise, do nothing.

        Args:
            request_id: The ID(s) of the sequence group to abort.
        """
        if isinstance(request_id, str):
            request_id = (request_id,)
        request_ids = set(request_id)
        for state_queue in [self.waiting, self.running, self.swapped]:
            aborted_groups: List[SequenceGroup] = []
            for seq_group in state_queue:
                if not request_ids:
                    # Using 'break' here may add two extra iterations,
                    # but is acceptable to reduce complexity.
                    break
                if seq_group.request_id in request_ids:
                    # Appending aborted group into pending list.
                    aborted_groups.append(seq_group)
                    request_ids.remove(seq_group.request_id)
            for aborted_group in aborted_groups:
                # Remove the sequence group from the state queue.
                state_queue.remove(aborted_group)
                for seq in aborted_group.get_seqs():
                    if seq.is_finished():
                        continue
                    seq.status = SequenceStatus.FINISHED_ABORTED
                    self.free_seq(seq)
                    self.free_sid(aborted_group.sid)

    def has_unfinished_seqs(self) -> bool:
        return (
            len(self.waiting) != 0 or len(self.running) != 0 or len(self.swapped) != 0
        )

    def get_num_unfinished_seq_groups(self) -> int:
        return len(self.waiting) + len(self.running) + len(self.swapped)

    def _get_prompt_limit(self) -> int:
        return min(
            self.scheduler_config.max_model_len,
            self.scheduler_config.max_num_batched_tokens,
        )

    def _schedule_prefills(
        self, waiting_queue: deque
    ) -> tuple[deque, list[SchedulerPrefillOutputs]]:
        ignored_seq_groups: list[SequenceGroup] = []
        seq_groups: list[SequenceGroup] = []
        # We don't sort waiting queue because we assume it is sorted.
        # Copy the queue so that the input queue is not modified.
        # TODO: Need to consider sorting to minimize padding
        # TODO: Implement micro-batching
        waiting_queue = deque([s for s in waiting_queue])
        # When using capture, use max_num_prefill_tokens instead of max_num_batched_tokens.
        max_num_prefill_tokens: int = self.capture_config.max_num_prefill_tokens
        num_curr_prefill_tokens: int = 0

        # First, schedule as many requests as possible from waiting_queue.
        while waiting_queue:
            seq_group: SequenceGroup = waiting_queue[0]
            waiting_seq = seq_group.get_seq()
            num_prompt_tokens = waiting_seq.get_num_new_tokens()
            prompt_limit = self._get_prompt_limit()
            if num_prompt_tokens > prompt_limit:
                logger.warning(
                    "Input prompt (%d tokens) is too long" " and exceeds limit of %d",
                    num_prompt_tokens,
                    prompt_limit,
                )
                waiting_seq.status = SequenceStatus.FINISHED_IGNORED
                ignored_seq_groups.append(seq_group)
                waiting_queue.popleft()
                continue

            alloc_status = self.block_manager.can_allocate(seq_group)
            if alloc_status == AllocStatus.LATER:
                break
            elif alloc_status == AllocStatus.NEVER:
                logger.warning(
                    "Input prompt (%d tokens) is too long"
                    " and exceeds the capacity of block_manager",
                    num_prompt_tokens,
                )
                waiting_seq.status = SequenceStatus.FINISHED_IGNORED
                ignored_seq_groups.append(seq_group)
                waiting_queue.popleft()
                continue

            waiting_queue.popleft()
            self.block_manager.allocate(seq_group)
            seq_group.get_seq().status = SequenceStatus.RUNNING
            seq_group.get_seq().sid = self.allocate_sid()
            # token_chunk_size seems to be number of tokens, not blocks.
            # Original vllm puts ScheduledSequenceGroup here.
            # To reduce complexity, put SequenceGroup here and
            # wrap it with ScheduledSequenceGroup in schedule() function.
            seq_groups.append(seq_group)
            num_curr_prefill_tokens += num_prompt_tokens

            if (
                self.capture_config.max_batch_size is not None
                and len(seq_groups) >= self.capture_config.max_batch_size
            ):
                break

        if len(seq_groups) > 0:
            self.prev_prompt = True

        # Sort scheduled_seq_groups by ascending order.
        seq_groups.sort(key=lambda x: x.get_seq().get_len(), reverse=False)

        const = CaptureConstant()
        micro_batches: list[SchedulerPrefillOutputs] = []
        curr_mb: list[ScheduledSequenceGroup] = []
        num_curr_mb_tokens = 0

        max_num_store_act_tokens: int = self.capture_config.max_num_store_act_tokens
        max_num_store_kv_tokens: int = self.capture_config.max_num_store_kv_tokens

        num_curr_store_act_tokens: int = 0
        num_curr_store_kv_tokens: int = 0

        mb_size = 0
        prefill_batch_size = 0
        for i, seq_group in enumerate(seq_groups):
            prompt_len = seq_group.get_seq().get_prompt_len()
            cond_mb_validation = (
                KVControl().mb_sizes is not None
                and mb_size == KVControl().mb_sizes[len(micro_batches)]
            )

            new_recompute_tokens, new_load_kv_tokens = (
                self.block_manager.get_num_blocked_indirect_tokens(seq_group.get_seq())
            )

            # # old condition
            # if (
            #     num_curr_mb_tokens + prompt_len
            # ) >= max_num_prefill_tokens:
            #     cond_mb_over = True

            cond_mb_over = False
            if const.flag_turn_on_icache and (
                num_curr_store_act_tokens + new_recompute_tokens
                >= max_num_store_act_tokens
            ):
                cond_mb_over = True

            if const.flag_turn_on_host_kv_cache and (
                num_curr_store_kv_tokens + new_load_kv_tokens >= max_num_store_kv_tokens
            ):
                cond_mb_over = True

            if cond_mb_over or cond_mb_validation:
                assert mb_size > 0, "max_num_prefill_tokens is too small."
                prefill_batch_size += len(curr_mb)
                micro_batches.append(SchedulerPrefillOutputs(curr_mb, []))
                curr_mb = []
                mb_size = 0
                num_curr_mb_tokens = 0
                num_curr_store_act_tokens = 0
                num_curr_store_kv_tokens = 0

            curr_mb.append(seq_group)
            mb_size += 1
            num_curr_mb_tokens += prompt_len
            num_curr_store_act_tokens += new_recompute_tokens
            num_curr_store_kv_tokens += new_load_kv_tokens

        if mb_size != 0:
            prefill_batch_size += len(curr_mb)
            micro_batches.append(SchedulerPrefillOutputs(curr_mb, []))

        if micro_batches:
            # Put ignored_seq_groups in the last micro batch.
            micro_batches[-1].ignored_seq_groups = ignored_seq_groups

            ctrl = KVControl()
            ctrl.set_last_batch_size(prefill_batch_size)
            ctrl.infowc(
                Colors.RED,
                f"(scheduler.py) {ctrl.curr_iter:,}. prompt_run (b={prefill_batch_size}, num_micro_batches={len(micro_batches)}) [free gpu: {self.block_manager.get_num_free_gpu_blocks():,}, free cpu: {self.block_manager.get_num_free_cpu_blocks():,}]",
            )

        return waiting_queue, micro_batches

    def _schedule_running(
        self, running_queue: deque, policy: Policy
    ) -> tuple[deque, list[SchedulerRunningOutputs]]:
        seq_groups: list[SequenceGroup] = []
        preempted: list[SequenceGroup] = []

        now = time.time()
        running_queue = policy.sort_by_priority(now, running_queue)
        while running_queue:
            seq_group: SequenceGroup = running_queue[0]
            num_running_tokens = (
                seq_group.get_seq().get_num_new_tokens()
            )  # capture doesn't support beam search.

            if num_running_tokens == 0:
                break

            running_queue.popleft()

            while not self.block_manager.can_append_slots(seq_group=seq_group):
                if running_queue:
                    victim_seq_group = running_queue.pop()
                    self._preempt(victim_seq_group)
                    preempted.append(victim_seq_group)
                else:
                    self._preempt(seq_group)
                    preempted.append(seq_group)
                    break

            else:
                self.block_manager.append_slots(seq_group)
                seq_groups.append(seq_group)

        seq_groups.sort(key=lambda x: x.get_seq().get_len(), reverse=False)

        const = CaptureConstant()

        if const.flag_batching_by_balance:
            bin_packer = CaptureBinPacker()
            gen_batch_size, micro_batches = bin_packer.pack(
                seq_groups, self.block_manager
            )
        else:
            micro_batches: list[SchedulerRunningOutputs] = []
            curr_mb: list[ScheduledSequenceGroup] = []
            curr_mb_recompute_tokens = 0
            curr_mb_load_kv_tokens = 0
            mb_size = 0
            gen_batch_size = 0
            # TODO: Need to consider num_recompute_tokens, num_host_tokens.
            for i, seq_group in enumerate(seq_groups):
                # WARNING: Create cond_host_over
                # new_recompute_tokens = self.block_manager.get_num_blocked_load_tokens(
                #     seq_group.get_seq()
                # )

                new_recompute_tokens, new_load_kv_tokens = (
                    self.block_manager.get_num_blocked_indirect_tokens(
                        seq_group.get_seq()
                    )
                )

                # cond_recompute_over = (
                #     self.capture_config.flag_turn_on_icache
                #     and (curr_mb_recompute_tokens + new_recompute_tokens)
                #     >= self.capture_config.max_num_load_tokens
                # )
                # cond_recompute_over = (
                #     curr_mb_recompute_tokens + new_recompute_tokens
                # ) >= self.capture_config.max_num_load_tokens

                cond_mb_over = False
                if const.flag_turn_on_icache and (
                    curr_mb_recompute_tokens + new_recompute_tokens
                    >= const.max_num_load_act_tokens
                ):
                    cond_mb_over = True

                if const.flag_turn_on_host_kv_cache and (
                    curr_mb_load_kv_tokens + new_load_kv_tokens
                    >= const.max_num_load_kv_tokens
                ):
                    cond_mb_over = True

                cond_mb_validation = (
                    KVControl().mb_sizes is not None
                    and mb_size == KVControl().mb_sizes[len(micro_batches)]
                )
                if cond_mb_over or cond_mb_validation:
                    gen_batch_size += len(curr_mb)
                    micro_batches.append(
                        SchedulerRunningOutputs(decode_seq_groups=curr_mb)
                    )
                    curr_mb = []
                    curr_mb_recompute_tokens = 0
                    curr_mb_load_kv_tokens = 0
                    mb_size = 0

                curr_mb.append(seq_group)
                # Use blocked tokens because recompute tokens are loaded in block units.
                curr_mb_recompute_tokens += new_recompute_tokens
                curr_mb_load_kv_tokens += new_load_kv_tokens
                mb_size += 1

            if curr_mb:
                gen_batch_size += len(curr_mb)
                micro_batches.append(SchedulerRunningOutputs(decode_seq_groups=curr_mb))

        if micro_batches:
            # Put preempted in the last micro batch.
            # preempted goes back to waiting queue.
            micro_batches[-1].preempted = preempted
            self.prev_prompt = False

            if const.max_recorded_batch_size < gen_batch_size:
                const.max_recorded_batch_size = gen_batch_size

            total_host_act_blocks = 0
            total_host_kv_blocks = 0
            for mb in micro_batches:
                for seq_group in mb.decode_seq_groups:
                    for block in self.block_manager.get_block_table(
                        seq_group.get_seq()
                    ).blocks:
                        if block.is_host_act_block:
                            total_host_act_blocks += 1
                        else:
                            total_host_kv_blocks += 1

            ctrl = KVControl()
            ctrl.set_last_batch_size(gen_batch_size)
            ctrl.infowc(
                Colors.BLUE,
                f"(scheduler.py) {ctrl.curr_iter:,}. generation (b={gen_batch_size}, num_micro_batches={len(micro_batches)}) [free gpu: {self.block_manager.get_num_free_gpu_blocks():,}, free cpu: {self.block_manager.get_num_free_cpu_blocks():,}]",
            )
            # ctrl.info(
            #     f"total_load_act_tokens={total_host_act_blocks:,}, total_load_kv_tokens={total_host_kv_blocks:,}"
            # )
            # ctrl.info(
            #     f"act_volume: {total_host_act_blocks * const.act_cache_block_size / 2**30:,.2f}"
            # )
            # ctrl.info(
            #     f"kv_volume: {total_host_kv_blocks * const.kv_cache_block_size / 2**30:,.2f}"
            # )

        return running_queue, micro_batches

    def _schedule(self) -> SchedulerOutputs:
        cond_full_batches = False
        if (
            self.capture_config.max_batch_size is not None
            and len(self.running) >= self.capture_config.max_batch_size
        ):
            prefill_micro_batches = []
            cond_full_batches = True

        if not cond_full_batches:
            remaining_waiting, prefill_micro_batches = self._schedule_prefills(
                self.waiting
            )

        if len(prefill_micro_batches) > 0:
            self.waiting = remaining_waiting
            ignored_seq_groups = prefill_micro_batches[-1].ignored_seq_groups

            num_prefill_groups = 0
            for mb in prefill_micro_batches:
                num_prefill_groups += len(mb.seq_groups)

            # SchedulerOutputs should contain ScheduledSequenceGroup, not PrefillOutputs.
            num_batched_tokens = 0
            scheduled_micro_batches: list[list[ScheduledSequenceGroup]] = []
            for mb in prefill_micro_batches:
                max_seq_len = 0
                scheduled_seq_groups: list[ScheduledSequenceGroup] = []

                for seq_group in mb.seq_groups:
                    scheduled_seq_groups.append(
                        ScheduledSequenceGroup(
                            seq_group=seq_group,
                            token_chunk_size=seq_group.get_seq().get_len(),
                        )
                    )
                    max_seq_len = max(max_seq_len, seq_group.get_seq().get_len())

                num_batched_tokens += max_seq_len * len(mb.seq_groups)
                # After prefill, go to running queue.
                self.running.extend(mb.seq_groups)
                scheduled_micro_batches.append(scheduled_seq_groups)

            return SchedulerOutputs(
                scheduled_micro_batches=scheduled_micro_batches,
                num_prefill_groups=num_prefill_groups,
                num_batched_tokens=num_batched_tokens,
                ignored_seq_groups=ignored_seq_groups,
                preempted=0,
                running_queue_size=len(self.running),
            )

        fcfs_policy = PolicyFactory.get_policy(policy_name="fcfs")
        remaining_running, running_micro_batches = self._schedule_running(
            self.running, fcfs_policy
        )

        # Put preempted at the end of micro_batch.
        if len(running_micro_batches) > 0:
            num_preempted = len(running_micro_batches[-1].preempted)
            self.waiting.extendleft(running_micro_batches[-1].preempted)
        else:
            num_preempted = 0

        self.running = remaining_running

        num_batched_tokens = 0
        scheduled_micro_batches: list[list[ScheduledSequenceGroup]] = []
        for mb in running_micro_batches:
            scheduled_seq_groups: list[ScheduledSequenceGroup] = []
            for seq_group in mb.decode_seq_groups:
                scheduled_seq_groups.append(
                    ScheduledSequenceGroup(
                        seq_group=seq_group,
                        token_chunk_size=1,
                    )
                )
            num_batched_tokens += len(mb.decode_seq_groups)
            self.running.extend(mb.decode_seq_groups)
            scheduled_micro_batches.append(scheduled_seq_groups)

        return SchedulerOutputs(
            scheduled_micro_batches=scheduled_micro_batches,
            num_prefill_groups=0,
            num_batched_tokens=num_batched_tokens,
            running_queue_size=len(self.running),
            preempted=num_preempted,
        )

    def schedule(self) -> tuple[list[list[SequenceGroupMetadata]], SchedulerOutputs]:
        scheduler_outputs = self._schedule()
        now = time.time()

        # mb_idx -> sg_idx -> SequenceGroupMetadata
        num_micro_batches = len(scheduler_outputs.scheduled_micro_batches)
        mb_sg_metadata_list: list[list[SequenceGroupMetadata]] = [
            [] for _ in range(num_micro_batches)
        ]

        is_prefill = True if scheduler_outputs.num_prefill_groups != 0 else False
        KVControl().is_prefill = is_prefill
        for mb_idx, micro_batch in enumerate(scheduler_outputs.scheduled_micro_batches):
            for scheduled_seq_group in micro_batch:
                seq_group = scheduled_seq_group.seq_group
                seq_group.maybe_set_first_scheduled_time(now)

                sid = seq_group.get_seq().sid
                seq = seq_group.get_seq()
                seq_data: SequenceData = seq.data
                block_table: CaptureBlockTable = self.block_manager.get_block_table(seq)

                if not is_prefill and self.capture_config.flag_compression:
                    sp_block_tables: list[CaptureSparseBlockTable] = []  # num_layers items
                    if HeteroControl().sp_block_managers[0].has_sp_blocks(sid):
                        for i in range(len(HeteroControl().sp_block_managers)):
                            sp_block_tables.append(
                                HeteroControl()
                                .sp_block_managers[i]
                                .get_block_table(sid)
                            )
                else:
                    sp_block_tables = None

                sg_metadata = SequenceGroupMetadata(
                    request_id=seq_group.request_id,
                    is_prompt=is_prefill,
                    seq_ids=[seq.seq_id],
                    seq_data=seq_data,
                    block_tables=block_table,
                    sampling_params=seq_group.sampling_params,
                    do_sample=True,
                    pooling_params=seq_group.pooling_params,
                    token_chunk_size=scheduled_seq_group.token_chunk_size,
                    state=seq_group.state,
                    sid=sid,
                    sp_block_tables=sp_block_tables,
                )
                mb_sg_metadata_list[mb_idx].append(sg_metadata)
            if KVControl().capture_config.flag_validation:
                print(
                    f"[iter={KVControl().curr_iter}] mb_idx={mb_idx} mb_size={len(mb_sg_metadata_list[mb_idx])}"
                )

        return mb_sg_metadata_list, scheduler_outputs

    def _preempt(self, seq_group: SequenceGroup):
        seqs = seq_group.get_seqs(status=SequenceStatus.RUNNING)
        for seq in seqs:
            seq.status = SequenceStatus.WAITING
            self.free_seq(seq)
            seq.reset_state_for_recompute()

    def free_seq(self, seq: Sequence):
        self.block_manager.free(seq)
        if HeteroControl().sp_block_managers is not None:
            for i in range(len(HeteroControl().sp_block_managers)):
                HeteroControl().sp_block_managers[i].free(seq.sid)
        self.free_sid(seq.sid)

    def free_finished_seq_groups(self) -> None:
        self.running = deque(
            seq_group for seq_group in self.running if not seq_group.is_finished()
        )

    def allocate_sid(self):
        assert self.free_sids
        return self.free_sids.pop(0)

    def free_sid(self, sid):
        self.free_sids.append(sid)
