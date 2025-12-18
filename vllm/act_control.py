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

import torch

from vllm.model_executor.capture_metadata import *
from vllm.capture_constant import *
from vllm.capture_memory import *
from vllm.control import *
from vllm.comp_control import *
from vllm import _custom_ops as ops
from vllm.timer import VTimer
from vllm.utils import *


class ActivationLoadController:
    def __init__(self, is_act=False):
        self.is_act = is_act
        self.cond_icache_load_range_done: list[bool] = None
        # load is performed in block units
        self.gpu_dst: list[torch.Tensor] = None
        self.gpu_src: list[torch.Tensor] = None
        self.host_dst_pairs: list[list[tuple[int, int]]] = None
        self.host_src_pairs: list[list[tuple[int, int]]] = None

        self.host_dst: list[torch.Tensor] = None
        self.host_src: list[torch.Tensor] = None

        self.flag_async_load_merging = False

    def create(self, num_micro_batches: int):
        self.cond_icache_load_range_done = [False for _ in range(num_micro_batches)]
        self.gpu_dst = [None for _ in range(num_micro_batches)]
        self.gpu_src = [None for _ in range(num_micro_batches)]
        self.host_dst_pairs = [None for _ in range(num_micro_batches)]  # (start, end)
        self.host_src_pairs = [None for _ in range(num_micro_batches)]

        # Used when flag_async_load_merging=False
        self.host_dst = [None for _ in range(num_micro_batches)]
        self.host_src = [None for _ in range(num_micro_batches)]

        self.flag_async_load_merging = CaptureConstant().flag_async_load_merging

    def create_mb(self, mb_idx: int, capture_metadata: CaptureMetadata):
        if self.is_act:
            gpu_block_gathering_table = (
                capture_metadata.load.gpu_act_block_gathering_table
            )
            host_block_gathering_table = (
                capture_metadata.load.host_act_block_gathering_table
            )
        else:
            gpu_block_gathering_table = None
            host_block_gathering_table = (
                capture_metadata.load.host_kv_block_gathering_table
            )
        self.cond_icache_load_range_done[mb_idx] = True

        if gpu_block_gathering_table is not None:
            self.gpu_dst[mb_idx] = torch.tensor(
                [item[0] for item in gpu_block_gathering_table],
                dtype=torch.long,
                device="cuda",
            )
            self.gpu_src[mb_idx] = torch.tensor(
                [item[1] for item in gpu_block_gathering_table],
                dtype=torch.long,
                device="cuda",
            )
        else:
            self.gpu_dst[mb_idx] = None
            self.gpu_src[mb_idx] = None

        if host_block_gathering_table is not None:
            host_dst = [item[0] for item in host_block_gathering_table]
            host_src = [item[1] for item in host_block_gathering_table]

            # TODO: If max_num_recompute_tokens is not None,
            # subtract load amount equal to recompute amount here
            flag_turn_on_host_kv_cache = CaptureConstant().flag_turn_on_host_kv_cache
            if (
                CaptureConstant().max_num_recompute_tokens is not None
                and flag_turn_on_host_kv_cache
            ):
                max_num_recompute_blocks = cdiv(
                    CaptureConstant().max_num_recompute_tokens,
                    CaptureConstant().block_size,
                )
                # If recompute tokens exist, don't load that amount
                len_host_dst = len(host_dst)
                # print(f"len_host_dst: {len_host_dst}")
                # print(f"ori_len host_dst: {len(host_dst)}")
                if len_host_dst <= max_num_recompute_blocks:
                    host_dst = []
                    host_src = []
                else:
                    host_dst = host_dst[max_num_recompute_blocks:]
                    host_src = host_src[max_num_recompute_blocks:]
                # print(f"new_len host_dst: {len(host_dst)}")

            if not self.flag_async_load_merging:
                # host_dst is the index for putting act from host into gpu_load_buf
                # So it's created on GPU.
                self.host_dst[mb_idx] = torch.tensor(
                    host_dst, dtype=torch.long, device="cuda"
                )
                self.host_src[mb_idx] = torch.tensor(
                    host_src, dtype=torch.long, device="cpu"
                )

        else:
            host_dst = []
            host_src = []

        if self.flag_async_load_merging:
            dst = []
            src = []
            self.host_dst_pairs[mb_idx] = []
            self.host_src_pairs[mb_idx] = []

            for i in range(len(host_dst)):
                if not src:
                    dst.append(host_dst[i])
                    src.append(host_src[i])
                    continue

                # TODO: Also handle left-continuous merge, not just right-continuous

                if (src[-1] + 1 == host_src[i]) and (dst[-1] + 1 == host_dst[i]):
                    dst.append(host_dst[i])
                    src.append(host_src[i])
                    continue
                else:
                    self.host_dst_pairs[mb_idx].append((dst[0], dst[-1]))
                    self.host_src_pairs[mb_idx].append((src[0], src[-1]))
                    # self.cond_icache_load_range_done[mb_idx] = True

                    dst.clear()
                    src.clear()
                    dst.append(host_dst[i])
                    src.append(host_src[i])

            if dst and src:
                self.host_dst_pairs[mb_idx].append((dst[0], dst[-1]))
                self.host_src_pairs[mb_idx].append((src[0], src[-1]))
                # self.cond_icache_load_range_done[mb_idx] = True

    def is_empty(self):
        return self.cond_icache_load_range_done is None

    def is_empty_mb(self, mb_idx: int):
        return not self.cond_icache_load_range_done[mb_idx]

    def reset(self):
        # Reset things that need to be reset every iteration.
        self.cond_icache_load_range_done = None
        self.gpu_dst: list[torch.Tensor] = None
        self.gpu_src: list[torch.Tensor] = None
        self.host_dst_pairs = None
        self.host_src_pairs = None

        self.host_dst: list[torch.Tensor] = None
        self.host_src: list[torch.Tensor] = None

    def load(
        self,
        layer_idx: int,
        mb_idx: int,
        cycle: int,
        capture_memory: CaptureMemory,
        capture_metadata: CaptureMetadata,
    ):

        assert not self.is_empty()
        if self.is_empty_mb(mb_idx):
            self.create_mb(mb_idx, capture_metadata)

        hct = HeteroControl()
        const = CaptureConstant()
        cond_load_act = self.is_act

        block_size = const.block_size
        hidden_size = const.hidden_size

        gpu_act_cache = None
        host_act_cache = None
        host_kv_cache = None

        # Return if there are no blocks to load
        if self.is_act and capture_metadata.load.num_load_act_blocks == 0:
            return
        elif not self.is_act and capture_metadata.load.num_load_host_kv_blocks == 0:
            return

        gpu_load_buf = capture_memory.get_gpu_load_buf(cycle, cond_load_act).tensor
        if cond_load_act:
            gpu_load_buf = gpu_load_buf.view(-1, block_size, hidden_size)
        else:  # kv
            gpu_load_buf = gpu_load_buf.view(2, -1, block_size, hidden_size)

        if capture_memory.has_gpu_act_cache():
            gpu_act_cache = capture_memory.gpu_act_caches[layer_idx].tensor
            gpu_act_cache = gpu_act_cache.view(-1, block_size, hidden_size)

        if capture_memory.has_host_act_cache():
            host_act_cache = capture_memory.host_act_caches[layer_idx].tensor
            host_act_cache = host_act_cache.view(-1, block_size, hidden_size)

        if capture_memory.has_host_kv_cache():
            host_kv_cache = capture_memory.host_kv_caches[layer_idx].tensor
            host_kv_cache = host_kv_cache.view(2, -1, block_size, hidden_size)

        with torch.cuda.stream(hct.stream_pcie):
            if self.is_act:
                nvtx_label = f"L{layer_idx}-B{mb_idx}-load_act"
            else:
                nvtx_label = f"L{layer_idx}-B{mb_idx}-load_kv"

            nvtx_push_range(nvtx_label)

            self.load_async(
                cond_load_act=cond_load_act,
                layer_idx=layer_idx,
                mb_idx=mb_idx,
                cycle=cycle,
                capture_metadata=capture_metadata,
                gpu_load_buf=gpu_load_buf,
                gpu_act_cache=gpu_act_cache,
                host_act_cache=host_act_cache,
                host_kv_cache=host_kv_cache,
            )

            nvtx_pop_range()

    def load_async(
        self,
        cond_load_act: bool,
        layer_idx: int,
        mb_idx: int,
        cycle: int,
        capture_metadata: CaptureMetadata,
        gpu_load_buf: torch.Tensor,
        gpu_act_cache: torch.Tensor,
        host_act_cache: torch.Tensor,
        host_kv_cache: torch.Tensor,
    ):
        # in block units
        gpu_dst = self.gpu_dst[mb_idx]
        gpu_src = self.gpu_src[mb_idx]
        host_dst = self.host_dst[mb_idx]
        host_src = self.host_src[mb_idx]
        host_dst_pairs = self.host_dst_pairs[mb_idx]
        host_src_pairs = self.host_src_pairs[mb_idx]

        if host_act_cache is not None or host_kv_cache is not None:
            # TODO: Add flag_act_load_merge option to disable merging
            nvtx_push_range("host copy")

            if self.flag_async_load_merging:

                # load_act profiling
                # torch.cuda.synchronize()
                # for num_blocks in range(CaptureConstant().max_num_load_kv_tokens // 16):
                #     # torch.cuda.empty_cache()
                #     # gc.collect()
                #     with VTimer() as t:
                #         gpu_load_buf[0][:num_blocks].copy_(
                #             host_kv_cache[0][:num_blocks], non_blocking=True
                #         )
                #         gpu_load_buf[1][:num_blocks].copy_(
                #             host_kv_cache[1][:num_blocks], non_blocking=True
                #         )
                #         torch.cuda.synchronize()
                #     print(f"load_act,66b,no,{num_blocks},{t.to_ms(float)}")
                # exit(-1)

                for i in range(len(host_dst_pairs)):
                    dst_start, dst_end = host_dst_pairs[i]
                    src_start, src_end = host_src_pairs[i]

                    if cond_load_act:
                        gpu_load_buf[dst_start : dst_end + 1].copy_(
                            host_act_cache[src_start : src_end + 1], non_blocking=True
                        )
                    else:
                        gpu_load_buf[0][dst_start : dst_end + 1].copy_(
                            host_kv_cache[0][src_start : src_end + 1], non_blocking=True
                        )
                        gpu_load_buf[1][dst_start : dst_end + 1].copy_(
                            host_kv_cache[1][src_start : src_end + 1], non_blocking=True
                        )
            else:
                # gpu_load_buf[host_dst] = host_act_cache[host_src].to("cuda")
                # gpu_load_buf[host_dst].copy_(
                #     host_act_cache[host_src], non_blocking=True
                # )
                for i in range(len(host_dst)):
                    if cond_load_act:
                        gpu_load_buf[host_dst[i]].copy_(
                            host_act_cache[host_src[i]], non_blocking=True
                        )
                    else:
                        gpu_load_buf[0][host_dst[i]].copy_(
                            host_kv_cache[0][host_src[i]], non_blocking=True
                        )
                        gpu_load_buf[1][host_dst[i]].copy_(
                            host_kv_cache[1][host_src[i]], non_blocking=True
                        )
            nvtx_pop_range()

        if (gpu_act_cache is not None) and cond_load_act:
            # host_kv has no gpu copy.
            nvtx_push_range("gpu copy")
            gpu_load_buf[gpu_dst] = gpu_act_cache[gpu_src]
            nvtx_pop_range()


class ActivationStoreController:
    def __init__(self, is_act: bool = False):
        self.cache_block_size = CaptureConstant().block_size
        self.is_act = is_act

        # NOTE: Buffer for storing indices to save activations to icache.
        # Reinitialized every iteration.
        # row_index indicates which row of input_cache to save to.
        # token_indices indicates which token from hidden_state to save to row_idx.
        self.cond_icache_insert_pos_done: list[bool] = (
            None  # Whether insert pos for this mb has been stored.
        )
        self.gpu_dst_icache_indices: list[torch.Tensor] = None
        self.gpu_src_act_indices: list[torch.Tensor] = None
        self.host_dst_icache_indices: list[torch.Tensor] = None
        self.host_src_act_indices: list[torch.Tensor] = None

    def create(self, num_micro_batches: int):
        self.cond_icache_insert_pos_done = [False for _ in range(num_micro_batches)]
        self.gpu_dst_icache_indices = [None for _ in range(num_micro_batches)]
        self.gpu_src_act_indices = [None for _ in range(num_micro_batches)]
        self.host_dst_icache_indices = [None for _ in range(num_micro_batches)]
        self.host_src_act_indices = [None for _ in range(num_micro_batches)]

    def create_mb(self, mb_idx: int, capture_metadata: CaptureMetadata):
        gpu_dst_icache_indices: list[int] = []
        host_dst_icache_indices: list[int] = []

        gpu_src_act_indices: list[int] = []
        host_src_act_indices: list[int] = []

        icache_insert_metadata_list = (
            capture_metadata.store.ind_cache_insert_metadata_list
        )

        for i, meta_tuple in enumerate(icache_insert_metadata_list):
            if self.is_act:
                meta: IndirectCacheInsertMetadata = meta_tuple.act
            else:
                meta: IndirectCacheInsertMetadata = meta_tuple.kv

            # Which token position this insert starts from in act.
            # e.g., if act has seq_lens [37, 400, 120],
            # start_token_idx = [0, 37, 437]
            start_token_idx: int = meta.start_token_idx

            # How many tokens to store
            gpu_num_tokens = meta.gpu_num_tokens
            host_num_tokens = meta.host_num_tokens

            # metadata's token_indices is the token_index within that sequence
            # Must add start_token_idx.
            # For example, if token_indices = [0, 1, 2]
            # and start_token_idx = 4,
            # act[4, 5, 6] are the act vectors to save this time.
            gpu_physical_block_numbers = meta.gpu_physical_block_numbers
            gpu_block_offsets = meta.gpu_block_offsets
            gpu_token_indices = meta.gpu_token_indices

            host_physical_block_numbers = meta.host_physical_block_numbers
            host_block_offsets = meta.host_block_offsets
            host_token_indices = meta.host_token_indices

            for j in range(gpu_num_tokens):
                gpu_dst_icache_indices.append(
                    gpu_physical_block_numbers[j] * self.cache_block_size
                    + gpu_block_offsets[j]
                )
                gpu_src_act_indices.append(start_token_idx + gpu_token_indices[j])

            for j in range(host_num_tokens):
                host_dst_icache_indices.append(
                    host_physical_block_numbers[j] * self.cache_block_size
                    + host_block_offsets[j]
                )
                host_src_act_indices.append(start_token_idx + host_token_indices[j])

        gpu_dst_icache_indices = torch.tensor(gpu_dst_icache_indices, device="cuda")
        gpu_src_act_indices = torch.tensor(gpu_src_act_indices, device="cuda")

        # naive host-gpu transfer (many kernel calls)
        host_dst_icache_indices = torch.tensor(host_dst_icache_indices, device="cpu")
        host_src_act_indices = torch.tensor(host_src_act_indices, device="cuda")

        self.cond_icache_insert_pos_done[mb_idx] = True
        self.gpu_dst_icache_indices[mb_idx] = gpu_dst_icache_indices
        self.gpu_src_act_indices[mb_idx] = gpu_src_act_indices
        self.host_dst_icache_indices[mb_idx] = host_dst_icache_indices
        self.host_src_act_indices[mb_idx] = host_src_act_indices

    def is_empty(self):
        return self.cond_icache_insert_pos_done is None

    def is_empty_mb(self, mb_idx):
        return not self.cond_icache_insert_pos_done[mb_idx]

    def reset(self):
        # Reset things that need to be reset every iteration.
        self.cond_icache_insert_pos_done = None
        self.gpu_dst_icache_indices = None
        self.gpu_src_act_indices = None
        self.host_dst_icache_indices = None
        self.host_src_act_indices = None

    def store(
        self,
        layer_idx: int,
        mb_idx: int,
        cycle: int,
        capture_memory: CaptureMemory,
        capture_metadata: CaptureMetadata,
        act: torch.Tensor = None,
        k: torch.Tensor = None,
        v: torch.Tensor = None,
    ):
        wct = WorkerControl()
        hct = HeteroControl()
        const = CaptureConstant()

        if (
            not wct.after_profile
            or capture_metadata.store.ind_cache_insert_metadata_list is None
            or len(capture_metadata.store.ind_cache_insert_metadata_list) == 0
        ):
            return

        cond_save_act = self.is_act and const.flag_turn_on_icache
        cond_save_kv = not self.is_act and const.flag_turn_on_host_kv_cache

        # TODO: Change to compression shape
        is_prefill = capture_metadata.req.is_prefill

        hidden_size = const.hidden_size

        gpu_store_buf: torch.Tensor = capture_memory.get_gpu_store_buf(
            cycle, self.is_act
        ).tensor
        host_store_buf: torch.Tensor = capture_memory.get_host_store_buf(
            cycle, self.is_act
        ).tensor

        if cond_save_act:
            # Store act
            gpu_store_buf = gpu_store_buf.view(-1, hidden_size)
            host_store_buf = host_store_buf.view(-1, hidden_size)
        elif cond_save_kv:
            # Store KV
            gpu_store_buf = gpu_store_buf.view(2, -1, hidden_size)
            host_store_buf = host_store_buf.view(2, -1, hidden_size)
        else:
            raise ValueError("Invalid store type")

        if self.is_empty_mb(mb_idx):
            self.create_mb(mb_idx, capture_metadata)

        gpu_act_cache_view = None
        host_act_cache_view = None
        host_kv_cache_view = None

        if capture_memory.has_gpu_act_cache():
            gpu_i_cache = capture_memory.gpu_act_caches[layer_idx].tensor
            gpu_act_cache_view = gpu_i_cache.view(-1, hidden_size)

        if capture_memory.has_host_act_cache():
            host_i_cache = capture_memory.host_act_caches[layer_idx].tensor
            host_act_cache_view = host_i_cache.view(-1, hidden_size)

        if capture_memory.has_host_kv_cache():
            host_kv_cache = capture_memory.host_kv_caches[layer_idx].tensor
            host_kv_cache_view = host_kv_cache.view(
                2,
                -1,
                hidden_size,
            )

        with torch.cuda.stream(hct.stream_store):
            if self.is_act:
                nvtx_label = f"L{layer_idx}-B{mb_idx}-store_act"
            else:
                nvtx_label = f"L{layer_idx}-B{mb_idx}-store_kv"

            nvtx_push_range(nvtx_label)

            self.store_async(
                is_prefill=is_prefill,
                layer_idx=layer_idx,
                mb_idx=mb_idx,
                cycle=cycle,
                capture_memory=capture_memory,
                capture_metadata=capture_metadata,
                gpu_store_buf=gpu_store_buf,
                host_store_buf=host_store_buf,
                gpu_act_cache=gpu_act_cache_view,
                host_act_cache=host_act_cache_view,
                host_kv_cache=host_kv_cache_view,
                act=act,
                k=k,
                v=v,
            )

            nvtx_pop_range()

    def store_async(
        self,
        is_prefill: bool,
        layer_idx: int,
        mb_idx: int,
        cycle: int,
        capture_memory: CaptureMemory,
        capture_metadata: CaptureMetadata,
        gpu_store_buf: torch.Tensor,
        host_store_buf: torch.Tensor,
        gpu_act_cache: torch.Tensor,
        host_act_cache: torch.Tensor,
        host_kv_cache: torch.Tensor,
        act: torch.Tensor = None,
        k: torch.Tensor = None,
        v: torch.Tensor = None,
    ):
        hct = HeteroControl()

        gpu_dst_icache_indices = self.gpu_dst_icache_indices[mb_idx]
        gpu_src_act_indices = self.gpu_src_act_indices[mb_idx]
        host_dst_icache_indices = self.host_dst_icache_indices[mb_idx]
        host_src_act_indices = self.host_src_act_indices[mb_idx]

        if len(gpu_src_act_indices) == 0 and len(host_src_act_indices) == 0:
            # No store
            return

        if gpu_src_act_indices.shape[0] > 0:
            with NVTX("store_act_gpu"):
                selected_tokens = act[gpu_src_act_indices]
                num_selected_tokens = selected_tokens.shape[0]
                if is_prefill:
                    gpu_store_buf[:num_selected_tokens].copy_(selected_tokens)
                    hct.events_hidden_states_ready.record(hct.stream_store)
                    # hct.events_act_buf_ready.wait(hct.stream_store)
                    gpu_act_cache.index_copy_(
                        0, gpu_dst_icache_indices, gpu_store_buf[:num_selected_tokens]
                    )
                else:
                    # In decode, amount is small so serialize
                    gpu_act_cache.index_copy_(
                        0, gpu_dst_icache_indices, selected_tokens
                    )
                    hct.events_hidden_states_ready.record(hct.stream_store)

        if host_src_act_indices.shape[0] > 0:
            if self.is_act:
                nvtx_label = (
                    f"L{layer_idx}-B{mb_idx}-wait-prev-store-for-store_act-host"
                )
            else:
                nvtx_label = f"L{layer_idx}-B{mb_idx}-wait-prev-store-for-store_kv-host"

            # async store
            nvtx_push_range(nvtx_label)
            # hct.worker_act_store_task_queue[pcie_cycle % 2].join()
            if self.is_act:
                if hct.worker_act_store_futures[cycle % 2] is not None:
                    hct.worker_act_store_futures[cycle % 2].result()
            else:
                if hct.worker_kv_store_futures[cycle % 2] is not None:
                    hct.worker_kv_store_futures[cycle % 2].result()
            nvtx_pop_range()

            num_host_transfer_tokens = len(host_src_act_indices)

            with NVTX("candi 1"):
                if self.is_act:
                    selected_tokens = act[host_src_act_indices]
                    # if is_prefill:
                    gpu_store_buf[:num_host_transfer_tokens].copy_(selected_tokens)
                    hct.events_hidden_states_ready.record(hct.stream_store)

                else:  # save kv
                    selected_key = k[host_src_act_indices]
                    selected_value = v[host_src_act_indices]

                    # TODO: Probably don't need to wait for forward when saving KV?
                    gpu_store_buf[0][:num_host_transfer_tokens].copy_(selected_key)
                    gpu_store_buf[1][:num_host_transfer_tokens].copy_(selected_value)
                    hct.events_hidden_states_ready.record(hct.stream_store)

            # non_blocking copy from gpu_store_buf to host_store_buf
            if is_prefill:
                hct.events_act_stored[cycle % 2].wait(hct.stream_store)
                if self.is_act:
                    host_store_buf[:num_host_transfer_tokens].copy_(
                        gpu_store_buf[:num_host_transfer_tokens], non_blocking=True
                    )
                else:
                    host_store_buf[0][:num_host_transfer_tokens].copy_(
                        gpu_store_buf[0][:num_host_transfer_tokens], non_blocking=True
                    )
                    host_store_buf[1][:num_host_transfer_tokens].copy_(
                        gpu_store_buf[1][:num_host_transfer_tokens], non_blocking=True
                    )

            else:  # decode
                with NVTX("candi 2"):
                    if self.is_act:
                        host_store_buf[:num_host_transfer_tokens].copy_(
                            gpu_store_buf[:num_host_transfer_tokens],
                            non_blocking=True,
                        )
                    else:  # kv
                        host_store_buf[0][:num_host_transfer_tokens].copy_(
                            gpu_store_buf[0][:num_host_transfer_tokens],
                            non_blocking=True,
                        )
                        host_store_buf[1][:num_host_transfer_tokens].copy_(
                            gpu_store_buf[1][:num_host_transfer_tokens],
                            non_blocking=True,
                        )

            hct.events_act_stored[cycle % 2].record(hct.stream_store)

            if self.is_act:
                hct.worker_act_store_futures[cycle % 2] = hct.worker_act_store[
                    cycle % 2
                ].submit(
                    store_worker,
                    is_prefill=is_prefill,
                    is_act=self.is_act,
                    event_act_stored=hct.events_act_stored[cycle % 2],
                    host_buf=host_store_buf,
                    host_caches=(host_act_cache if self.is_act else host_kv_cache),
                    host_dst_indices=host_dst_icache_indices,
                    num_host_transfer_tokens=num_host_transfer_tokens,
                )
            else:
                hct.worker_kv_store_futures[cycle % 2] = hct.worker_kv_store[
                    cycle % 2
                ].submit(
                    store_worker,
                    is_prefill=is_prefill,
                    is_act=self.is_act,
                    event_act_stored=hct.events_act_stored[cycle % 2],
                    host_buf=host_store_buf,
                    host_caches=(host_act_cache if self.is_act else host_kv_cache),
                    host_dst_indices=host_dst_icache_indices,
                    num_host_transfer_tokens=num_host_transfer_tokens,
                )


class ActivationControl:
    def __init__(self, cache_block_size: int, flag_compression: bool = False):
        self.cache_block_size = cache_block_size
        self.flag_compression = flag_compression

        # self.load_control = ActivationLoadController()
        # self.store_control = ActivationStoreController()

        self.load_act_control = ActivationLoadController(is_act=True)
        self.load_kv_control = ActivationLoadController(is_act=False)
        self.store_act_control = ActivationStoreController(is_act=True)
        self.store_kv_control = ActivationStoreController(is_act=False)

    def reset(self):
        # Reset things that need to be reset every iteration.

        self.load_act_control.reset()
        self.load_kv_control.reset()
        self.store_act_control.reset()
        self.store_kv_control.reset()

    def create(self, num_micro_batches: int, is_prefill: bool = False):
        # self.load_control.create(num_micro_batches)
        # self.store_control.create(num_micro_batches)

        self.load_act_control.create(num_micro_batches)
        self.load_kv_control.create(num_micro_batches)
        self.store_act_control.create(num_micro_batches)
        self.store_kv_control.create(num_micro_batches)
