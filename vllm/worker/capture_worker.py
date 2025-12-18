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

"""A GPU worker class."""

import gc
import os
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
import torch.distributed
import torch.multiprocessing as mp
import math

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    LoadConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VisionLanguageConfig,
    CaptureConfig,
)
from vllm.distributed import (
    broadcast_tensor_dict,
    ensure_model_parallel_initialized,
    init_distributed_environment,
    set_custom_all_reduce,
)
from vllm.lora.request import LoRARequest
from vllm.model_executor import set_random_seed
from vllm.sequence import ExecuteModelRequest, PoolerOutput, SamplerOutput
from vllm.worker.capture_cache_engine import CaptureCacheEngine
from vllm.worker.embedding_model_runner import EmbeddingModelRunner
from vllm.worker.capture_model_runner import *
from vllm.worker.worker_base import WorkerBase
from vllm.kvcontrol import *
from vllm.control import *
from vllm.logger import *
from vllm.core.capture_sparse_block_manager import *
from vllm.capture_constant import CaptureConstant


class CaptureWorker(WorkerBase):
    """A worker class that executes (a partition of) the model on a GPU.

    Each worker is associated with a single GPU. The worker is responsible for
    maintaining the KV cache and executing the model on the GPU. In case of
    distributed inference, each worker is assigned a partition of the model.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        scheduler_config: SchedulerConfig,
        device_config: DeviceConfig,
        cache_config: CacheConfig,
        load_config: LoadConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        lora_config: Optional[LoRAConfig] = None,
        vision_language_config: Optional[VisionLanguageConfig] = None,
        speculative_config: Optional[SpeculativeConfig] = None,
        is_driver_worker: bool = False,
        capture_config: Optional[CaptureConfig] = None,
    ) -> None:
        ctrl = KVControl()
        self.model_config = model_config
        self.parallel_config = parallel_config
        self.scheduler_config = scheduler_config
        self.device_config = device_config
        self.cache_config = cache_config
        self.local_rank = local_rank
        self.rank = rank
        self.distributed_init_method = distributed_init_method
        self.lora_config = lora_config
        self.load_config = load_config
        self.capture_config = capture_config
        self.is_driver_worker = is_driver_worker
        if self.is_driver_worker:
            assert self.rank == 0, "The driver worker must have rank 0."

        if self.model_config.trust_remote_code:
            # note: lazy import to avoid importing torch before initializing
            from vllm.utils import init_cached_hf_modules

            init_cached_hf_modules()
        self.vision_language_config = vision_language_config
        if self.vision_language_config:
            assert (
                not self.lora_config
            ), "To be tested: vision language model with LoRA settings."

        # ModelRunnerClass = (
        #     EmbeddingModelRunner if self.model_config.embedding_mode else ModelRunner
        # )
        self.model_runner = CaptureModelRunner(
            model_config,
            parallel_config,
            scheduler_config,
            device_config,
            cache_config,
            load_config=load_config,
            lora_config=self.lora_config,
            kv_cache_dtype=self.cache_config.cache_dtype,
            is_driver_worker=is_driver_worker,
            vision_language_config=vision_language_config,
            capture_config=capture_config,
        )
        # Uninitialized cache engine. Will be initialized by
        # initialize_cache.
        self.cache_engine: CaptureCacheEngine = None

        # Initialize gpu_cache as embedding models don't initialize kv_caches

        # [flash-attn]
        # kv_cache: layer_idx -> [2, num_blocks, block_size, num_kv_heads, head_size]
        # i_cache: layer_idx -> [num_blocks, block_size, num_kv_heads, head_size]

        # [xformers]
        # kv_cache: layer_idx -> [2, num_blocks, block_size * num_kv_heads * head_size]
        # i_cache: layer_idx -> [num_blocks, block_size * num_kv_heads * head_size]
        self.gpu_kv_caches: Optional[list[torch.Tensor]] = None
        self.gpu_i_caches: Optional[list[torch.Tensor]] = None
        self.host_kv_caches: Optional[list[torch.Tensor]] = None
        self.host_i_caches: Optional[list[torch.Tensor]] = None
        self.recompute_bufs: Optional[list[torch.Tensor]] = None
        self.act_bufs: Optional[list[torch.Tensor]] = None
        self.host_act_bufs: Optional[list[torch.Tensor]] = None

        hct = HeteroControl()
        for i in range(hct.num_pipes):
            hct.events_act_loaded[i] = torch.cuda.Event(enable_timing=False)
            hct.events_kv_loaded[i] = torch.cuda.Event(enable_timing=False)
            hct.events_recompute_done[i] = torch.cuda.Event(enable_timing=False)
            hct.events_layer_norm_done[i] = torch.cuda.Event(enable_timing=False)
            hct.events_qkv_done[i] = torch.cuda.Event(enable_timing=False)
            hct.events_attn_done[i] = torch.cuda.Event(enable_timing=False)
            hct.events_act_stored[i] = torch.cuda.Event(
                enable_timing=False, interprocess=True
            )

        for i in range(2):
            hct.events_wgt_qkv_loaded[i] = torch.cuda.Event(enable_timing=False)
            hct.events_wgt_loaded[i] = torch.cuda.Event(enable_timing=False)

        for i in range(2):
            for j in range(self.capture_config.max_num_micro_batches):
                hct.events_forward_done[i][j] = torch.cuda.Event(enable_timing=False)

        hct.events_hidden_states_ready = torch.cuda.Event(enable_timing=False)

        # hct.event_time_forward_start = torch.cuda.Event(enable_timing=True)
        # hct.event_time_forward_end = torch.cuda.Event(enable_timing=True)

        hct.stream_act_load = torch.cuda.Stream(priority=-2)
        hct.stream_act_store = torch.cuda.Stream()
        hct.stream_wgt_load = torch.cuda.Stream(priority=0)
        hct.stream_recompute = torch.cuda.Stream()
        hct.stream_forward = torch.cuda.default_stream()

        hct.stream_pcie = torch.cuda.Stream()
        hct.stream_store = torch.cuda.Stream()
        hct.stream_compute = torch.cuda.default_stream()

        hct.r_kv_pad = torch.zeros(
            capture_config.max_num_load_act_tokens,
            model_config.get_hidden_size() * 2,  # for kv
            dtype=model_config.dtype,
            device="cuda",
        )

    def init_device(self) -> None:
        if self.device_config.device.type == "cuda":
            # torch.distributed.all_reduce does not free the input tensor until
            # the synchronization point. This causes the memory usage to grow
            # as the number of all_reduce calls increases. This env var disables
            # this behavior.
            # Related issue:
            # https://discuss.pytorch.org/t/cuda-allocation-lifetime-for-inputs-to-distributed-all-reduce/191573
            os.environ["TORCH_NCCL_AVOID_RECORD_STREAMS"] = "1"

            # This env var set by Ray causes exceptions with graph building.
            os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.cuda.set_device(self.device)

            _check_if_gpu_supports_dtype(self.model_config.dtype)
            torch.cuda.empty_cache()
            self.init_gpu_memory = torch.cuda.mem_get_info()[0]
        else:
            raise RuntimeError(f"Not support device type: {self.device_config.device}")
        # Initialize the distributed environment.
        init_worker_distributed_environment(
            self.parallel_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
        )
        # Set random seed.
        set_random_seed(self.model_config.seed)

    def load_model(self):
        self.model_runner.load_model()

        hct = HeteroControl()
        const = CaptureConstant()
        if self.capture_config.flag_overlap:
            hct.create_weight_table(
                self.model_config.get_num_layers(self.parallel_config)
            )

            params_dict = self.model_runner.model.named_parameters()
            self.model_runner.model.init_weight_table(
                params_dict=params_dict,
                flag_all_weight_on_host=self.capture_config.flag_all_weight_on_host,
                flag_init_weight_on_gpu=const.flag_init_weight_on_gpu,
            )

            hct.gpu_wgt_buf = [
                HeteroModelLayer.create_buffer(hct.params[0]),
                HeteroModelLayer.create_buffer(hct.params[0]),
            ]

    def save_sharded_state(
        self,
        path: str,
        pattern: Optional[str] = None,
        max_size: Optional[int] = None,
    ) -> None:
        self.model_runner.save_sharded_state(
            path,
            pattern=pattern,
            max_size=max_size,
        )

    @torch.inference_mode()
    def determine_num_available_blocks(
        self,
    ) -> Tuple[int, int]:  # (num_gpu_kv_blocks, num_gpu_i_blocks)
        """Profiles the peak memory usage of the model to determine how many
        KV blocks may be allocated without OOMs.

        The engine will first conduct a profiling of the existing memory usage.
        Then, it calculate the maximum possible number of GPU and CPU blocks
        that can be allocated with the remaining free memory.

        .. tip::
            You may limit the usage of GPU memory
            by adjusting the `gpu_memory_utilization` parameter.
        """
        # WARNING: CaptureWorker returns (num_gpu_kv_blocks, num_gpu_i_blocks) instead of num_cpu_blocks
        # Profile the memory usage of the model and get the maximum number of
        # cache blocks that can be allocated with the remaining free memory.
        torch.cuda.empty_cache()

        # Execute a forward pass with dummy inputs to profile the memory usage
        # of the model.
        self.model_runner.profile_run()

        # Calculate the number of blocks that can be allocated with the
        # profiled peak memory.
        torch.cuda.synchronize()
        free_gpu_memory, total_gpu_memory = torch.cuda.mem_get_info()
        # NOTE(woosuk): Here we assume that the other processes using the same
        # GPU did not change their memory usage during the profiling.
        peak_memory = self.init_gpu_memory - free_gpu_memory
        assert peak_memory > 0, (
            "Error in memory profiling. This happens when the GPU memory was "
            "not properly cleaned up before initializing the vLLM instance."
        )

        # block_size considers all num_layers
        # buf_block_size considers only 1 layer
        const = CaptureConstant()
        ctrl = KVControl()
        kv_cache_block_size_bytes = const.kv_cache_block_size
        act_cache_block_size_bytes = const.act_cache_block_size
        num_kv_blocks = 0
        num_i_blocks = 0

        prof_remain_memory = (
            total_gpu_memory * self.cache_config.gpu_memory_utilization - peak_memory
        )

        num_kv_blocks, num_i_blocks = CaptureWorkerBlockCalculator(
            total_gpu_mem_size=total_gpu_memory,
            peak_gpu_mem_size=peak_memory,
            remain_gpu_mem_size=prof_remain_memory,
        ).determine_num_available_blocks()

        gc.collect()
        torch.cuda.empty_cache()
        WorkerControl().after_profile = True
        return num_kv_blocks, num_i_blocks

    def initialize_cache(self, num_gpu_kv_blocks: int, num_gpu_i_blocks: int) -> None:
        """Allocate GPU and CPU KV cache with the specified number of blocks.

        This also warms up the model, which may record CUDA graphs.
        """
        # raise_if_cache_size_invalid(
        #     num_gpu_blocks,
        #     self.cache_config.block_size,
        #     self.model_config.max_model_len,
        # )

        self.capture_config.num_gpu_kv_blocks = num_gpu_kv_blocks
        self.capture_config.num_gpu_act_blocks = num_gpu_i_blocks

        self._init_cache_engine()
        self._warm_up_model()

    def _init_cache_engine(self):
        self.cache_engine = CaptureCacheEngine(
            self.cache_config,
            self.model_config,
            self.parallel_config,
            self.capture_config,
        )
        self.capture_memory = self.cache_engine.cm

        # Init background worker process

    def _warm_up_model(self) -> None:
        # NOTE: Capture doesn't support executing CUDA graph.
        # if not self.model_config.enforce_eager:
        #     self.model_runner.capture_model(self.gpu_cache)

        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(self.model_config.seed)

    def cache_swap(
        self,
        blocks_to_swap_in: torch.Tensor,
        blocks_to_swap_out: torch.Tensor,
        blocks_to_copy: torch.Tensor,
    ) -> None:
        # NOTE: Capture doesn't support swapping out blocks.
        # Issue cache operations.
        if blocks_to_copy.numel() > 0:
            self.cache_engine.copy(blocks_to_copy)

    @torch.inference_mode()
    def execute_model(
        self, execute_model_req: Optional[ExecuteModelRequest] = None
    ) -> list[list[Union[SamplerOutput, PoolerOutput]]]:

        micro_batches_metadata_list: list[list[SequenceGroupMetadata]] = []
        for execute_model_req in execute_model_req:
            if execute_model_req is None:
                seq_group_metadata_list = None
            else:
                seq_group_metadata_list = execute_model_req.seq_group_metadata_list
                micro_batches_metadata_list.append(seq_group_metadata_list)

        if self.is_driver_worker:
            assert seq_group_metadata_list is not None
            assert execute_model_req is not None
            num_micro_batches = len(micro_batches_metadata_list)
            data: Dict[str, Any] = {
                "num_micro_batches": num_micro_batches,
            }
            broadcast_tensor_dict(data, src=0)
        else:
            data = broadcast_tensor_dict(src=0)
            num_micro_batches = data["num_micro_batches"]

        # If there is no input, we don't need to execute the model.
        if num_micro_batches == 0:
            return []

        outputs = self.model_runner.execute_model(
            micro_batches_metadata_list,
            capture_memory=self.capture_memory,
        )

        return [outputs]

    def add_lora(self, lora_request: LoRARequest) -> bool:
        raise NotImplementedError()

    def remove_lora(self, lora_id: int) -> bool:
        raise NotImplementedError()

    def list_loras(self) -> Set[int]:
        raise NotImplementedError()

    @property
    def max_model_len(self) -> int:
        return self.model_config.max_model_len

    @property
    def vocab_size(self) -> int:
        return self.model_runner.vocab_size

    def get_cache_block_size_bytes(self):
        raise NotImplementedError(
            "Please use get_kv_cache_block_size_bytes() or get_i_cache_block_size_bytes() if you use capture"
        )

    def get_kv_cache_block_size_bytes(self) -> int:
        """Get the size of the KV cache block size in bytes."""
        return CaptureCacheEngine.get_kv_cache_block_size(
            self.cache_config, self.model_config, self.parallel_config
        )

    def get_kv_cache_buf_block_size_bytes(self) -> int:
        return CaptureCacheEngine.get_kv_cache_buf_block_size(
            self.cache_config, self.model_config, self.parallel_config
        )

    def get_i_cache_block_size_bytes(self) -> int:
        return CaptureCacheEngine.get_i_cache_block_size(
            self.cache_config,
            self.model_config,
            self.parallel_config,
            self.capture_config,
        )

    def get_i_cache_buf_block_size_bytes(self) -> tuple[int, int]:
        # Return (ori_size, comp_size)
        return CaptureCacheEngine.get_i_cache_buf_block_size(
            self.cache_config, self.model_config, self.capture_config
        )

    def get_sm_cache_block_size_bytes(self) -> int:
        return CaptureCacheEngine.get_sm_cache_block_size(
            self.cache_config,
            self.model_config,
            self.parallel_config,
            self.capture_config,
        )


def init_worker_distributed_environment(
    parallel_config: ParallelConfig,
    rank: int,
    distributed_init_method: Optional[str] = None,
    local_rank: int = -1,
) -> None:
    """Initialize the distributed environment."""
    set_custom_all_reduce(not parallel_config.disable_custom_all_reduce)

    init_distributed_environment(
        parallel_config.world_size, rank, distributed_init_method, local_rank
    )

    ensure_model_parallel_initialized(
        parallel_config.tensor_parallel_size, parallel_config.pipeline_parallel_size
    )


def _check_if_gpu_supports_dtype(torch_dtype: torch.dtype):
    # Check if the GPU supports the dtype.
    if torch_dtype == torch.bfloat16:
        compute_capability = torch.cuda.get_device_capability()
        if compute_capability[0] < 8:
            gpu_name = torch.cuda.get_device_name()
            raise ValueError(
                "Bfloat16 is only supported on GPUs with compute capability "
                f"of at least 8.0. Your {gpu_name} GPU has compute capability "
                f"{compute_capability[0]}.{compute_capability[1]}. "
                "You can use float16 instead by explicitly setting the"
                "`dtype` flag in CLI, for example: --dtype=half."
            )


def raise_if_cache_size_invalid(num_gpu_blocks, block_size, max_model_len) -> None:
    if num_gpu_blocks <= 0:
        raise ValueError(
            "No available memory for the cache blocks. "
            "Try increasing `gpu_memory_utilization` when "
            "initializing the engine."
        )
    max_seq_len = block_size * num_gpu_blocks
    if max_model_len > max_seq_len:
        raise ValueError(
            f"The model's max seq len ({max_model_len}) "
            "is larger than the maximum number of tokens that can be "
            f"stored in KV cache ({max_seq_len}). Try increasing "
            "`gpu_memory_utilization` or decreasing `max_model_len` when "
            "initializing the engine."
        )


# Determine the number of available blocks and weight rows
class CaptureWorkerBlockCalculator:
    def __init__(
        self, total_gpu_mem_size: int, peak_gpu_mem_size: int, remain_gpu_mem_size: int
    ):
        # gpu_mem_size(prof_remain_memory): int = total_gpu_memory * gpu_memory_utilization - peak_memory
        self.total_gpu_mem_size = total_gpu_mem_size
        self.peak_gpu_mem_size = peak_gpu_mem_size

        self.gpu_mem_size = remain_gpu_mem_size

    def determine_num_available_blocks(self) -> tuple[int, int]:
        const = CaptureConstant()
        ctrl = KVControl()

        if const.capture_config.flag_no_gpu_cache:
            if (
                not const.flag_init_weight_on_gpu
                and not const.capture_config.flag_all_weight_on_host
            ):
                # Also check when loading weights to GPU even with no GPU cache
                self.step_1_buf_size_calculcation()
                self.step_2_wgt_on_gpu_calculation()
            return 0, 0

        # All sizes are in bytes

        self.kv_cache_block_size_bytes = const.kv_cache_block_size
        self.act_cache_block_size_bytes = const.act_cache_block_size

        self.num_kv_blocks = 0
        self.num_i_blocks = 0

        self.step_1_buf_size_calculcation()

        hct = HeteroControl()
        num_layers = len(hct.params)
        const.wgt_size = 0
        dtype_bytes = 2  # Currently only using 2 bytes
        for i in range(num_layers):
            const.wgt_size += hct.params[i].get_layer_size_bytes(dtype_bytes)

        if const.capture_config.flag_all_weight_on_host:
            const.gpu_wgt_ratio = 0
            const.host_wgt_ratio = 1
            const.host_wgt_size = const.wgt_size
            const.remain_host_mem_size -= const.host_wgt_size
        else:
            self.step_2_wgt_on_gpu_calculation()
            const.remain_host_mem_size -= const.host_wgt_size

        # if (
        #     not const.flag_init_weight_on_gpu
        #     and not const.capture_config.flag_all_weight_on_host
        # ):
        #     self.step_2_wgt_on_gpu_calculation()
        #     return 0, 0

        self.step_3_gpu_kv_blocks_calculation()

        return self.num_kv_blocks, self.num_i_blocks

    def step_1_buf_size_calculcation(self):
        const = CaptureConstant()
        ctrl = KVControl()

        load_buf_size = 2 * const.load_buf_size
        store_buf_size = 2 * const.store_buf_size

        ctrl.info(f"[buf sizes]")
        ctrl.info(f"load_buf_size (2x): {load_buf_size / 1024 / 1024:,.2f} MB")
        ctrl.info(f"store_buf_size (2x): {store_buf_size / 1024 / 1024:,.2f} MB")

        self.gpu_mem_size -= load_buf_size
        self.gpu_mem_size -= store_buf_size

        kv_buf_size = const.kv_buf_size
        self.gpu_mem_size -= kv_buf_size
        ctrl.info(f"kv_buf_size: {kv_buf_size / 1024 / 1024:,.2f} MB")

    def step_2_wgt_on_gpu_calculation(self):
        # Handling case where part of the weight is loaded onto GPU
        hct = HeteroControl()
        const = CaptureConstant()
        ctrl = KVControl()
        wgt_size = const.wgt_size

        print(
            f"(step 2) remain_gpu_mem_size: {self.gpu_mem_size / 1024 / 1024 / 1024:,.2f} GB"
        )

        if const.flag_init_weight_on_gpu:
            # Weights are already loaded on GPU
            const.gpu_wgt_ratio = 1
            const.host_wgt_ratio = 0
            # self.gpu_mem_size already excludes GPU weight size, so don't modify it
            const.gpu_wgt_size = wgt_size
            const.host_wgt_size = 0

        else:
            const.gpu_wgt_ratio = self.gpu_mem_size / float(wgt_size)
            const.host_wgt_ratio = 1 - const.gpu_wgt_ratio

            # Only call set_gpu_wgt_ratio when loading partially
            hct.set_gpu_wgt_ratio(const.gpu_wgt_ratio)
            # Calculate the exact size of weights loaded on GPU
            const.gpu_wgt_size = int(hct.get_gpu_wgt_size())
            const.host_wgt_size = const.wgt_size - const.gpu_wgt_size
            self.gpu_mem_size -= const.gpu_wgt_size

        ctrl.info(f"[GPU Weight Ratio]")
        ctrl.info(f"wgt_size: {wgt_size / 1024 / 1024 / 1024:,.2f} GB")
        ctrl.info(f"wgt_size in GPU: {const.gpu_wgt_size / 1024 / 1024 / 1024:,.2f} GB")
        ctrl.info(f"GPU Weight Ratio: {const.gpu_wgt_ratio:.2f}")
        ctrl.info(
            f"Remain GPU memory: {self.gpu_mem_size / 1024 / 1024 / 1024:,.2f} GB"
        )

    def step_3_gpu_kv_blocks_calculation(self):
        const = CaptureConstant()
        if (
            const.capture_config.enable_capture
            and const.capture_config.flag_turn_on_icache
        ):
            # [capture on]

            num_prof_kv_blocks = int(
                self.gpu_mem_size // self.kv_cache_block_size_bytes
            )
            if const.capture_config.kvc_ratio == 0:
                self.num_kv_blocks = 0
            elif const.capture_config.kvc_ratio == 1:
                self.num_kv_blocks = num_prof_kv_blocks
            else:
                self.num_kv_blocks = math.floor(
                    num_prof_kv_blocks * const.capture_config.kvc_ratio
                )

            # NOTE: 'al' stands for all_layer, meaning block count is multiplied by num_layers
            num_remain_kv_blocks = num_prof_kv_blocks - self.num_kv_blocks

            # num_al_remain_kv_blocks -= num_act_buf_blocks + num_recompute_buf_blocks
            self.num_i_blocks = 2 * num_remain_kv_blocks

        else:
            num_prof_kv_blocks = int(
                self.gpu_mem_size // self.kv_cache_block_size_bytes
            )
            self.num_kv_blocks = num_prof_kv_blocks

    def print_calculation_result(self):
        const = CaptureConstant()
        ctrl = KVControl()
        logger.info(f"{Colors.GREEN}[Profiling Result]{Colors.RESET}")
        # ctrl.infowc(Colors.GREEN, "[Profiling Result]")
        ctrl.info(
            f"Total GPU memory: {self.total_gpu_mem_size / 1024 / 1024 / 1024:.2f} GB"
        )
        ctrl.info(
            f"Peak memory usage: {self.peak_gpu_mem_size / 1024 / 1024 / 1024:.2f} GB"
        )
        ctrl.info(
            f"model: {const.capture_config.model_name} ({const.model_config.get_num_layers(const.parallel_config)} layers)"
        )
        ctrl.info(
            f"KV cache block size (for all layers): {self.kv_cache_block_size_bytes / 1024 / 1024:,.2f} MB"
        )
        ctrl.info(
            f"I cache block size: {self.act_cache_block_size_bytes / 1024 / 1024:,.2f} MB"
        )
        ctrl.info(f"# of GPU KV blocks: {self.num_kv_blocks:,}")
        ctrl.info(f"# of GPU I blocks: {self.num_i_blocks:,}")
        ctrl.info()
