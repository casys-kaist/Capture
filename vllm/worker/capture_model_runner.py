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

from copy import deepcopy
from vllm.attention.backends.capture_xformers import *
from vllm.capture_memory import CaptureMemory
from vllm.core.capture_sparse_block_manager import *
from vllm.worker.model_runner import *
from vllm.model_executor.capture_metadata import *


class CaptureModelRunner(ModelRunner):
    def __init__(
        self,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        scheduler_config: SchedulerConfig,
        device_config: DeviceConfig,
        cache_config: CacheConfig,
        load_config: LoadConfig,
        lora_config: Optional[LoRAConfig],
        kv_cache_dtype: Optional[str] = "auto",
        is_driver_worker: bool = False,
        vision_language_config: Optional[VisionLanguageConfig] = None,
        capture_config: Optional[CaptureConfig] = None,
    ):
        super().__init__(
            model_config,
            parallel_config,
            scheduler_config,
            device_config,
            cache_config,
            load_config,
            lora_config,
            kv_cache_dtype,
            is_driver_worker,
            vision_language_config,
            capture_config=capture_config,
        )
        # Currently only implemented on XFormers.
        self.attn_backend = CaptureXFormersBackend

    @torch.inference_mode()
    def profile_run(self) -> None:
        # Enable top-k sampling to reflect the accurate memory usage.
        sampling_params = SamplingParams(top_p=0.99, top_k=self.vocab_size - 1)
        max_num_batched_tokens = (
            self.capture_config.max_num_store_act_tokens
            + self.capture_config.max_num_store_kv_tokens
        )
        max_num_seqs = self.scheduler_config.max_num_seqs

        # Profile memory usage with max_num_sequences sequences and the total
        # number of tokens equal to max_num_batched_tokens.
        seqs: list[SequenceGroupMetadata] = []
        # Additional GPU memory may be needed for vision encoding, which needs
        # to be accounted for when calculating the GPU blocks for
        # vLLM blocker manager.
        # To exercise the worst scenario for GPU memory consumption,
        # the number of seqs (batch_size) is chosen to maximize the number
        # of images processed.
        if self.vision_language_config:
            max_num_seqs = min(
                max_num_seqs,
                int(
                    max_num_batched_tokens
                    / self.vision_language_config.image_feature_size
                ),
            )
        for group_id in range(max_num_seqs):
            seq_len = max_num_batched_tokens // max_num_seqs + (
                group_id < max_num_batched_tokens % max_num_seqs
            )
            seq_data, fake_multi_modal_input = _prepare_fake_inputs(seq_len)
            seq = SequenceGroupMetadata(
                request_id=str(group_id),
                seq_ids=[group_id],
                is_prompt=True,
                seq_data=seq_data,
                sampling_params=sampling_params,
                block_tables=None,
                lora_request=None,
                multi_modal_data=fake_multi_modal_input,
            )
            seqs.append(seq)

        dummy_cache = [None] * self.model_config.get_num_layers(self.parallel_config)
        # self.execute_model(
        #     [seqs, deepcopy(seqs)],
        #     gpu_kv_caches=dummy_cache,
        #     gpu_i_caches=dummy_cache,
        #     host_kv_caches=dummy_cache,
        #     host_i_caches=dummy_cache,
        #     recompute_bufs=dummy_cache,
        #     act_bufs=dummy_cache,
        #     decomp_act_bufs=dummy_cache,
        #     host_act_bufs=dummy_cache,
        #     host_smv_caches=dummy_cache,
        #     host_smi_caches=dummy_cache,
        #     host_ro_caches=dummy_cache,
        #     gpu_smv_bufs=dummy_cache,
        #     gpu_smi_bufs=dummy_cache,
        #     gpu_ro_bufs=dummy_cache,
        #     host_smv_bufs=dummy_cache,
        #     host_smi_bufs=dummy_cache,
        #     host_ro_bufs=dummy_cache,
        #     sp_block_managers=[],
        #     mean_exp_caches=dummy_cache,
        #     is_profile=True,
        # )
        self.execute_model(
            [seqs, deepcopy(seqs)],
            capture_memory=CaptureMemoryFactory.create_dummy(),
            is_profile=True,
        )
        torch.cuda.synchronize()
        return

    def prepare_input_tensors(
        self, seq_group_metadata_list: list[SequenceGroupMetadata], is_profile=False
    ) -> tuple[torch.Tensor, torch.Tensor, CaptureMetadata]:
        # Capture doesn't support multi-GPU inference.
        assert self.is_driver_worker
        assert len(seq_group_metadata_list) != 0

        if is_profile:
            cmb = CapturePrefillMetadataBasisFactory(
                self.block_size, self.parallel_config, after_profile=False
            ).create(seq_group_metadata_list)

        else:
            is_prefill = seq_group_metadata_list[0].is_prompt
            if is_prefill:
                cmb = CapturePrefillMetadataBasisFactory(
                    self.block_size, self.parallel_config, after_profile=True
                ).create(seq_group_metadata_list)
            else:
                cmb = CaptureDecodeMetadataBasisFactory(
                    self.block_size,
                    self.parallel_config,
                    after_profile=True,
                    flag_compression=self.capture_config.flag_compression,
                ).create(seq_group_metadata_list)

        input_tokens, input_positions, capture_metadata = CaptureMetadata.from_basis(
            cmb, "cuda"
        )

        return input_tokens, input_positions, capture_metadata

    @torch.inference_mode()
    def execute_model(
        self,
        micro_batches_metadata_list: list[list[SequenceGroupMetadata]],
        capture_memory: CaptureMemory,
        is_profile=False,
    ) -> Optional[list[SamplerOutput]]:
        # micro_batch is of type list[SequenceGroupMetadata].

        micro_batches: list[CaptureMicroBatch] = []
        num_mb_recompute_blocks: list[int] = []
        for seq_group_metadata_list in micro_batches_metadata_list:
            input_tokens, input_positions, capture_metadata = (
                self.prepare_input_tensors(seq_group_metadata_list, is_profile)
            )

            query_lens = None
            is_prefill = capture_metadata.req.is_prefill
            if is_prefill:
                query_lens = capture_metadata.req.seq_lens
            else:
                query_lens = [1 for _ in seq_group_metadata_list]

            sampling_metadata = SamplingMetadata.prepare(
                seq_group_metadata_list,
                seq_lens=capture_metadata.req.seq_lens,
                query_lens=query_lens,
                device="cuda",
                pin_memory=True,
            )
            micro_batches.append(
                CaptureMicroBatch(
                    input_tokens, input_positions, capture_metadata, sampling_metadata
                )
            )

            # num_mb_recompute_blocks.append(capture_metadata.num_recompute_blocks)

            # load balancing for icache
            # if KVControl().capture_config.flag_turn_on_icache:
            #     # reciprocal of load block count
            #     if capture_metadata.host_i_block_gathering_table is None:
            #         num_host_i_block_gathering = 0
            #     else:
            #         num_host_i_block_gathering = len(
            #             capture_metadata.host_i_block_gathering_table
            #         )

            #     if num_host_i_block_gathering == 0:
            #         num_mb_recompute_blocks.append(1)
            #     else:
            #         len(capture_metadata.host_i_block_gathering_table)
            #         num_mb_recompute_blocks.append(1.0 / num_host_i_block_gathering)

        # Execute the model.
        num_total_recompute_blocks = sum(num_mb_recompute_blocks)
        recomp_token_ratios: list[float] = []

        if not KVControl().capture_config.flag_turn_on_icache:
            num_total_recompute_blocks = 0

        # micro batch load balancing
        # if num_total_recompute_blocks != 0:
        #     for blocks in num_mb_recompute_blocks:
        #         recomp_token_ratios.append(blocks / float(num_total_recompute_blocks))

        #     print(f"recompute_token_ratios:")
        #     print(recomp_token_ratios)
        #     HeteroControl().set_load_ranges(
        #         num_micro_batches=len(micro_batches),
        #         recomp_tokens_ratios=recomp_token_ratios,
        #     )
        # else:
        #     num_micro_batches = len(micro_batches)
        #     HeteroControl().set_load_ranges(
        #         num_micro_batches=num_micro_batches,
        #         recomp_tokens_ratios=[
        #             1.0 / num_micro_batches for _ in range(num_micro_batches)
        #         ],
        #     )

        capture_model_input = CaptureModelInput(
            micro_batches=micro_batches,
            capture_memory=capture_memory,
        )
        mb_hidden_states = self.model(capture_model_input)

        for i in range(len(mb_hidden_states)):
            mb_hidden_states[i] = self.model.compute_logits(
                mb_hidden_states[i],
                capture_model_input.micro_batches[i].sampling_metadata,
            )

        # Only perform sampling in the driver worker.
        if not self.is_driver_worker:
            return None

        # Sample the next token.
        outputs: list[SamplerOutput] = []
        for i in range(len(mb_hidden_states)):
            logits = mb_hidden_states[i]
            sampling_metadata = capture_model_input.micro_batches[i].sampling_metadata
            output = self.model.sample(
                logits=logits,
                sampling_metadata=sampling_metadata,
            )
            outputs.append(output)

        return outputs


def _prepare_fake_inputs(seq_len: int):
    """Prepare fake inputs for profile run."""
    prompt_tokens = [0] * seq_len
    fake_image_input = None
    return SequenceData(prompt_tokens), fake_image_input
