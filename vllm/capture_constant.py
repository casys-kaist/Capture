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
from vllm._internal import BaseSingleTon

from vllm.config import ModelConfig, ParallelConfig, CaptureConfig, CacheConfig
from vllm.utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    is_pin_memory_available,
    _get_dtype_size,
)
from vllm.control import *

recomp_slope = {
    "opt-6.7b": 0.00751170515542503,
    "opt-13b": 0.0115977957193583,
    "opt-30b": 0.0214831341386192,
    "opt-66b": 0.0349744817731028,
}
recomp_intercept = {
    "opt-6.7b": 1.29367675815588,
    "opt-13b": 0.0625491089264152,
    "opt-30b": 0.24662838358784,
    "opt-66b": 1.73263524048272,
}

load_kv_slope = {
    "opt-6.7b": 0.0103262459348271,
    "opt-13b": 0.0129123154570219,
    "opt-30b": 0.0180729045140738,
    "opt-66b": 0.0232236531458913,
}
load_kv_intercept = {
    "opt-6.7b": 0.0293304966235794,
    "opt-13b": 0.165748945700749,
    "opt-30b": 0.172157007700271,
    "opt-66b": 0.142168380863737,
}


def T_recompute_ms(model_name: str, num_blocks: int):
    match model_name:
        case "opt-6.7b":
            return 0.00751170515542503 * num_blocks + 1.29367675815588

        case "opt-13b":
            # return 0.0115977957193583 * num_blocks + 0.0625491089264152 # RTX 4090
            return 0.0170315241911281 * num_blocks - 0.0234241903184822 # A6000

        case "opt-30b":
            # return 0.0214831341386192 * num_blocks + 0.24662838358784 # RTX 4090
            return 0.0335186535206586 * num_blocks - 0.202053167001245 # A6000

        case "opt-66b":
            return 0.0349744817731028 * num_blocks + 1.73263524048272


def T_load_wgt_ms(model_name: str, rate: float):
    match model_name:
        case "opt-6.7b":
            return 15.8218181818182 * rate + 0.0760000000000023

        case "opt-13b":
            return 24.8030303030303 * rate + 0.0593333333333348

        case "opt-30b":
            return 48.5678787878788 * rate + 0.0906666666666638

        case "opt-66b":
            return 80.2018181818182 * rate + 0.114000000000004


def T_load_kv_ms(model_name: str, num_blocks: int):
    match model_name:
        case "opt-6.7b":
            return 0.0103262459348271 * num_blocks + 0.0293304966235794

        case "opt-13b":
            return 0.0129123154570219 * num_blocks + 0.165748945700749

        case "opt-30b":
            return 0.0180729045140738 * num_blocks + 0.172157007700271

        case "opt-66b":
            return 0.0232236531458913 * num_blocks + 0.142168380863737


# Class for checking memory usage when allocating memory according to CaptureConfig
class CaptureConstant(BaseSingleTon):
    def init(self):
        pass

    def init_config(
        self,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        cache_config: CacheConfig,
        capture_config: CaptureConfig,
    ):
        self.model_config = model_config
        self.parallel_config = parallel_config
        self.cache_config = cache_config
        self.capture_config = capture_config

        self.flag_compression = capture_config.flag_compression
        self.flag_turn_on_icache = capture_config.flag_turn_on_icache
        self.flag_async_load_merging = capture_config.flag_async_load_merging
        self.flag_mixed_attn_cache = capture_config.flag_mixed_attn_cache
        self.flag_equal_cache_size = capture_config.flag_equal_cache_size
        self.flag_allocate_by_round_robin = capture_config.flag_allocate_by_round_robin
        self.flag_allocate_by_balance = capture_config.flag_allocate_by_balance
        self.flag_batching_by_balance = capture_config.flag_batching_by_balance

        self.block_size = cache_config.block_size
        self.num_layers = model_config.get_num_layers(parallel_config)
        self.num_heads = model_config.get_num_attention_heads(parallel_config)
        self.head_dim = model_config.get_head_size()
        # hidden_size can be replaced by comp_hidden_size
        self.hidden_size = model_config.get_hidden_size()
        self.ori_hidden_size = model_config.get_hidden_size()
        self.model_dtype = model_config.dtype
        self.cache_dtype = self.model_dtype

        # if cache_config.cache_dtype == "auto":
        #     self.cache_dtype = model_config.dtype
        # else:
        #     self.cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        # self.max_num_load_tokens = capture_config.max_num_load_tokens
        # self.max_num_prefill_tokens = capture_config.max_num_prefill_tokens
        self.max_num_recompute_tokens = capture_config.max_num_recompute_tokens
        self.max_batch_size = capture_config.max_batch_size
        self.max_recorded_batch_size = 0

        self.max_num_load_act_tokens = capture_config.max_num_load_act_tokens
        self.max_num_load_kv_tokens = capture_config.max_num_load_kv_tokens
        self.max_num_store_act_tokens = capture_config.max_num_store_act_tokens
        self.max_num_store_kv_tokens = capture_config.max_num_store_kv_tokens

        self.num_host_act_blocks = 0  # ACT_init + ACT_remain
        self.num_host_kv_blocks = 0  # KV_init + KV_remain

        self.num_host_act_init_blocks = 0  # ACT_init
        self.num_host_act_remain_blocks = 0  # ACT_remain
        self.num_host_kv_init_blocks = 0  # KV_init
        self.num_host_kv_remain_blocks = 0  # KV_remain

        # For host-memory constrained mode
        if (
            capture_config.host_mem_size_GB is not None
            and capture_config.host_mem_size_GB > 0
        ):
            self.host_mem_size_GB = (
                capture_config.host_mem_size_GB
            )  # initial_size (immutable)
            self.remain_host_mem_size = (
                self.host_mem_size_GB * 2**30
            )  # remaining host memory size for block allocation
        else:
            self.host_mem_size_GB = 0
            self.remain_host_mem_size = 0

        self.ratio_act_cache: float = (
            None  # ratio of act_cache in total cache (set by cache_engine)
        )
        self.ratio_act_cache_remain: float = (
            None  # ACT_remain / (ACT_remain + KV_remain)
        )
        self.cond_has_recomp_budget: bool = (
            False  # True if T_recomp > 0 (GPU act cache recompute is possible)
        )

        # if self.flag_host_mem_constraint and not self.flag_mixed_attn_cache:
        #     # Calculate when host memory size is constrained.
        #     determine_host_mem_cache()

        # # Temporarily print capacity of host KV/ACT cache
        # if self.flag_turn_on_icache and not self.flag_host_mem_constraint:
        #     self.num_host_act_blocks = capture_config.num_host_act_blocks
        #     KVControl().info(
        #         f"host_act_cache_size: {self.host_act_cache_size / 1024 / 1024 / 1024:,.2f} GB"
        #     )
        # if self.flag_turn_on_host_kv_cache and not self.flag_host_mem_constraint:
        #     self.num_host_kv_blocks = capture_config.num_host_kv_blocks
        #     KVControl().info(
        #         f"host_kv_cache_size: {self.host_kv_cache_size / 1024 / 1024 / 1024:,.2f} GB"
        #     )

        # self.flag_mixed_host_cache = False
        # if (
        #     self.flag_turn_on_icache
        #     and self.num_host_act_blocks > 0
        #     and self.num_host_kv_blocks > 0
        # ):
        #     # If using both host_act_cache and host_kv_cache, it's a mixed host cache.
        #     self.flag_mixed_host_cache = True

        # TODO: Add logic to decide weight allocation (host vs GPU) based on flag_all_weight_on_host and model size
        self.flag_init_weight_on_gpu = determine_init_weight_on_gpu()
        self.gpu_wgt_ratio: float = None  # ratio of GPU-allocated weight to total weight
        self.host_wgt_ratio: float = None
        self.wgt_size: int = None
        self.gpu_wgt_size: int = None
        self.host_wgt_size: int = None

        self.print_initial_config()

    def print_initial_config(self):
        ctrl = KVControl()
        ctrl.infowc(Colors.GREEN, "[(CaptureConstant) Initial Configuration]")
        ctrl.infowc(Colors.CYAN, "(model configurations)")
        ctrl.info(f"model: {self.capture_config.model_name}")
        ctrl.info(f"num_layers: {self.num_layers}")
        ctrl.info(f"num_heads: {self.num_heads:,}")
        ctrl.info(f"head_dim: {self.head_dim:,}")
        ctrl.info(f"hidden_size: {self.hidden_size:,}")
        ctrl.info()

        ctrl.infowc(Colors.CYAN, "(cache configurations)")
        ctrl.info(f"block_size: {self.block_size}")
        ctrl.info(f"host_mem_size_GB: {self.host_mem_size_GB:,}")
        ctrl.info(f"flag_turn_on_icache: {self.flag_turn_on_icache}")
        ctrl.info(f"flag_async_load_merging: {self.flag_async_load_merging}")
        ctrl.info(f"flag_mixed_attn_cache: {self.flag_mixed_attn_cache}")
        ctrl.info(f"flag_allocate_by_balance: {self.flag_allocate_by_balance}")
        ctrl.info(f"flag_batching_by_balance: {self.flag_batching_by_balance}")
        ctrl.info()

        ctrl.infowc(Colors.CYAN, "(baching configurations)")
        ctrl.info(f"max_batch_size: {self.max_batch_size}")
        ctrl.info(f"max_num_micro_batches: {self.capture_config.max_num_micro_batches}")
        ctrl.info(f"max_num_recompute_tokens: {self.max_num_recompute_tokens}")
        ctrl.info(f"max_num_requests: {self.capture_config.max_num_requests}")
        ctrl.info(f"max_num_mb_requests: {self.capture_config.max_num_mb_requests}")
        ctrl.info(
            f"max_num_store_act_tokens: {self.max_num_store_act_tokens:,} ({self.max_num_store_act_tokens // self.block_size} blocks)"
        )
        ctrl.info(
            f"max_num_store_kv_tokens: {self.max_num_store_kv_tokens:,} ({self.max_num_store_kv_tokens // self.block_size} blocks)"
        )
        ctrl.info(
            f"max_num_load_act_tokens: {self.max_num_load_act_tokens:,} ({self.max_num_load_act_tokens // self.block_size} blocks)"
        )
        ctrl.info(
            f"max_num_load_kv_tokens: {self.max_num_load_kv_tokens:,} ({self.max_num_load_kv_tokens // self.block_size} blocks)"
        )
        ctrl.info()

        ctrl.infowc(Colors.CYAN, "(capture-flags configurations)")
        ctrl.info(f"flag_profile: {self.capture_config.flag_profile}")
        ctrl.info(f"flag_info: {self.capture_config.flag_info}")
        ctrl.info(f"flag_no_gpu_cache: {self.capture_config.flag_no_gpu_cache}")
        ctrl.info(f"flag_tensor_save: {self.capture_config.flag_tensor_save}")
        ctrl.info(f"flag_validation: {self.capture_config.flag_validation}")
        ctrl.info(f"flag_breakdown: {self.capture_config.flag_breakdown}")
        ctrl.info(
            f"flag_all_weight_on_host: {self.capture_config.flag_all_weight_on_host}"
        )
        ctrl.info(f"flag_init_weight_on_gpu: {self.flag_init_weight_on_gpu}")

        ctrl.info()

    def print_cache_alloc_status(self):
        if self.gpu_wgt_size is None:
            self.gpu_wgt_size = 0

        ctrl = KVControl()
        ctrl.infowc(Colors.GREEN, "[(CaptureConstant) Cache Allocation Status]")
        ctrl.info(f"total host_mem_size_GB: {self.host_mem_size_GB:,.2f}")
        ctrl.info(f"total wgt_size: {self.wgt_size / 1024 / 1024 / 1024:,.2f} GB")
        ctrl.info(f"gpu_wgt_size: {self.gpu_wgt_size / 1024 / 1024 / 1024:,.2f} GB")
        ctrl.info(f"host_wgt_size: {self.host_wgt_size / 1024 / 1024 / 1024:,.2f} GB")
        ctrl.info()

        # ctrl.info(f"flag_alpha_is_act: {self.flag_alpha_is_act}")
        # ctrl.info(f"num_alpha_blocks: {self.num_alpha_blocks} blocks")
        # ctrl.info()

        ctrl.info(
            f"num_gpu_act_blocks: {self.capture_config.num_gpu_act_blocks:,} blocks ({self.capture_config.num_gpu_act_blocks * self.act_cache_block_size / 1024 / 1024 / 1024:,.2f} GB)"
        )
        ctrl.info(
            f"num_gpu_kv_blocks: {self.capture_config.num_gpu_kv_blocks:,} blocks ({self.capture_config.num_gpu_kv_blocks * self.kv_cache_block_size / 2**30:,.2f} GB)"
        )
        ctrl.info(
            f"num_host_act_blocks: {self.num_host_act_blocks:,} blocks ({self.num_host_act_blocks * self.act_cache_block_size / 2**30:,.2f} GB)"
        )
        ctrl.info(
            f"num_host_kv_blocks: {self.num_host_kv_blocks:,} blocks ({self.num_host_kv_blocks * self.kv_cache_block_size / 1024 / 1024 / 1024:,.2f} GB)"
        )

        ctrl.info()

    def get_kv_cache_shape(self, num_blocks: int, hidden_size: int) -> tuple:
        return (2, num_blocks, self.block_size * hidden_size)

    def get_act_cache_shape(self, num_blocks: int, hidden_size: int) -> tuple:
        return (num_blocks, self.block_size * self.hidden_size)

    # bytes = size multiplied by dtype size
    @property
    def kv_cache_block_size(self):
        return (
            2
            * self.num_layers
            * self.block_size
            * self.hidden_size
            * _get_dtype_size(self.cache_dtype)
        )

    @property
    def act_cache_block_size(self):
        return (
            self.num_layers
            * self.block_size
            * self.hidden_size
            * _get_dtype_size(self.cache_dtype)
        )

    @property
    def load_buf_size(self):
        num_load_buf_blocks = cdiv(
            self.max_num_load_act_tokens + self.max_num_load_kv_tokens * 2,
            self.block_size,
        )

        # if not self.flag_turn_on_icache:
        #     # Multiply by 2 to load KV.
        #     num_load_buf_blocks *= 2

        return (
            num_load_buf_blocks
            * self.block_size
            * self.hidden_size
            * _get_dtype_size(self.cache_dtype)
        )

    @property
    def store_buf_size(self):
        num_store_buf_blocks = cdiv(
            self.max_num_store_act_tokens + self.max_num_store_kv_tokens * 2,
            self.block_size,
        )

        if not self.flag_turn_on_icache:
            # Multiply by 2 to store KV.
            num_store_buf_blocks *= 2

        return (
            num_store_buf_blocks
            * self.block_size
            * self.hidden_size
            * _get_dtype_size(self.cache_dtype)
        )

    @property
    def kv_buf_size(self):
        num_kv_buf_blocks = cdiv(
            self.max_num_load_act_tokens + self.max_num_load_kv_tokens, self.block_size
        )
        # Multiply by 2 because KV uses 2 caches
        return (
            2
            * num_kv_buf_blocks
            * self.block_size
            * self.ori_hidden_size  # KV buffer is not compressed
            * _get_dtype_size(self.cache_dtype)
        )

    @property
    def host_act_cache_size(self):
        return self.num_host_act_blocks * self.act_cache_block_size

    @property
    def host_kv_cache_size(self):
        return self.num_host_kv_blocks * self.kv_cache_block_size

    @property
    def flag_host_mem_constraint(self):
        return self.host_mem_size_GB is not None and self.host_mem_size_GB > 0

    @property
    def flag_turn_on_host_kv_cache(self):
        return self.num_host_kv_blocks > 0

    @property
    def num_act_cache_block(self):
        return self.capture_config.num_gpu_act_blocks + self.num_host_act_blocks

    @property
    def num_kv_cache_block(self):
        # Capture does not use KV cache on GPU
        return self.num_host_kv_blocks


def determine_init_weight_on_gpu() -> bool:
    # Determine whether to initially allocate weights on GPU or host
    # If flag_all_weight_on_host is True, allocate on host (return False)
    # If GPU memory is smaller than model size, allocate on host (return False)
    # If all weights can fit on GPU, allocate on GPU (return True)

    const = CaptureConstant()
    model_name: str = const.capture_config.model_name
    model_size: int = {
        "llama-7b": 7e9,
        "llama-13b": 13e9,
        "llama-33b": 33e9,
        "llama-65b": 65e9,
        "opt-125m": 125e6,
        "opt-6.7b": 6.7e9,
        "opt-13b": 13e9,
        "opt-30b": 30e9,
        "opt-66b": 66e9,
    }[model_name]

    element_size = 2  # bytes
    flag_all_weight_on_host: bool = const.capture_config.flag_all_weight_on_host
    const.capture_config.model_name

    if flag_all_weight_on_host:
        return False

    gpu_mem_size = torch.cuda.mem_get_info()[0]
    if gpu_mem_size <= model_size * element_size:
        return False

    return True


def determine_host_mem_cache():
    const = CaptureConstant()

    assert const.flag_host_mem_constraint
    assert not const.capture_config.flag_mixed_attn_cache

    remain_host_mem_size = const.remain_host_mem_size

    if const.flag_turn_on_icache:
        const.num_host_act_blocks = remain_host_mem_size // const.act_cache_block_size
        const.capture_config.num_host_act_blocks = const.num_host_act_blocks
        return

    const.num_host_kv_blocks = remain_host_mem_size // const.kv_cache_block_size
    const.capture_config.num_host_kv_blocks = const.num_host_kv_blocks
    return


def determine_host_mem_cache_with_mixed_cache():
    # Determine num_host_act_blocks and num_host_kv_blocks based on flag_host_mem_constraint
    const = CaptureConstant()

    if not const.flag_host_mem_constraint:
        return None

    model_name = const.capture_config.model_name
    num_gpu_act_blocks = const.capture_config.num_gpu_act_blocks
    remain_host_mem_size = const.remain_host_mem_size

    num_host_act_blocks = 0
    num_host_kv_blocks = 0

    if const.gpu_wgt_ratio is not None:
        host_wgt_ratio: float = 1 - const.gpu_wgt_ratio
    else:
        host_wgt_ratio = 1

    T_load_wgt = T_load_wgt_ms(model_name, host_wgt_ratio)
    # alpha: num_blocks where T_load_wgt = T_recomp
    alpha = (T_load_wgt - recomp_intercept[model_name]) / recomp_slope[model_name]
    # T_recomp_gpu: time to recompute GPU act cache (multiplied by 1.2 for forward adjustment)
    T_recomp_gpu = 1.2 * T_recompute_ms(model_name, num_gpu_act_blocks)

    print(f"T_load_wgt: {T_load_wgt:.2f} ms")
    print(f"T_recomp_gpu: {T_recomp_gpu:.2f} ms")

    # If remain_budget > 0, allocate that many act blocks on host
    # If remain_budget < 0, allocate that many KV blocks on host (to gain recomp time)
    T_remain_budget = T_load_wgt - T_recomp_gpu
    print(f"T_remain_budget: {T_remain_budget:.2f} ms")
    if T_remain_budget >= 0:
        const.cond_has_recomp_budget = True
        # If T_remain_budget > 0, allocate act blocks on host for T_load_wgt duration
        num_blocks_during_budget = (
            T_load_wgt - recomp_intercept[model_name]
        ) / recomp_slope[model_name]
        num_blocks_during_budget = int(num_blocks_during_budget)

        num_host_act_blocks = num_blocks_during_budget  # ACT_init
        const.num_host_act_init_blocks = num_blocks_during_budget  # ACT_init

        # If memory for num_alpha_blocks exceeds host memory size, adjust num_alpha to use all available host memory
        if remain_host_mem_size < num_blocks_during_budget * const.act_cache_block_size:
            print(
                f"(capture_constant) remain_host_mem_size ({remain_host_mem_size/2**30:.2f} GB) < num_blocks_during_budget * const.act_cache_block_size ({num_blocks_during_budget * const.act_cache_block_size/2**30:.2f} GB)"
            )
            num_blocks_during_budget = (
                remain_host_mem_size // const.act_cache_block_size
            )
            num_host_act_blocks = num_blocks_during_budget  # ACT_init
            const.num_host_act_init_blocks = num_blocks_during_budget  # ACT_init

        remain_host_mem_size -= num_blocks_during_budget * const.act_cache_block_size
        print(f"host_wgt_ratio: {host_wgt_ratio}")
        print(f"remain_host_mem_size: {remain_host_mem_size // 2**30} GB")
    # elif T_remain_budget == 0:
    #     pass
    else:
        const.cond_has_recomp_budget = False
        num_blocks_during_budget = (
            math.fabs(T_remain_budget) - load_kv_intercept[model_name]
        ) / load_kv_slope[model_name]
        num_blocks_during_budget = int(num_blocks_during_budget)

        num_host_kv_blocks = num_blocks_during_budget  # KV_init
        const.num_host_kv_init_blocks = num_blocks_during_budget  # KV_init

        # If memory for num_alpha_blocks exceeds host memory size, adjust num_alpha to use all available host memory
        if remain_host_mem_size < num_blocks_during_budget * const.kv_cache_block_size:
            num_blocks_during_budget = remain_host_mem_size // const.kv_cache_block_size
            num_host_kv_blocks = num_blocks_during_budget  # KV_init
            const.num_host_kv_init_blocks = num_blocks_during_budget  # KV_init

        remain_host_mem_size -= num_blocks_during_budget * const.kv_cache_block_size

        print(f"host_wgt_ratio: {host_wgt_ratio}")
        print(f"remain_host_mem_size: {remain_host_mem_size // 2**30} GB")

    assert remain_host_mem_size > 0
    print(f"# ACT_init: {const.num_host_act_init_blocks} blocks")
    print(f"# KV_init: {const.num_host_kv_init_blocks} blocks")

    if remain_host_mem_size < const.act_cache_block_size:
        # Remaining host memory size is too small to allocate more
        const.num_host_act_blocks = int(num_host_act_blocks)
        const.num_host_kv_blocks = int(num_host_kv_blocks)
        const.capture_config.num_host_act_blocks = int(num_host_act_blocks)
        const.capture_config.num_host_kv_blocks = int(num_host_kv_blocks)
        return

    k = remain_host_mem_size
    a = const.act_cache_block_size
    c = recomp_slope[model_name]
    d = recomp_intercept[model_name]
    e = load_kv_slope[model_name]
    f = load_kv_intercept[model_name]

    # x is num_act_blocks after alpha
    x = (k * e - 2 * a * (d - f)) / (a * (e + 2 * c))
    y = (c * x + d - f) / e

    x = int(x)  # ACT_remain
    y = int(y)  # KV_remain

    const.num_host_act_remain_blocks = x
    const.num_host_kv_remain_blocks = y

    num_host_act_blocks += x  # ACT_init + ACT_remain
    num_host_kv_blocks += y  # KV_init + KV_remain

    # print(f"num_host_act_blocks: {num_host_act_blocks}")
    # print(f"num_host_kv_blocks: {num_host_kv_blocks}")

    num_host_act_blocks = int(num_host_act_blocks)
    num_host_kv_blocks = int(num_host_kv_blocks)

    if const.flag_equal_cache_size:
        # equal cache size means both cache sizes must be equal
        half_mem_size = const.remain_host_mem_size // 2
        num_host_act_blocks = half_mem_size // const.act_cache_block_size
        num_host_kv_blocks = half_mem_size // const.kv_cache_block_size
        # num_blocks = const.remain_host_mem_size // (3 * const.act_cache_block_size)
        # num_host_act_blocks = num_blocks
        # num_host_kv_blocks = num_blocks

    const.num_host_act_blocks = num_host_act_blocks
    const.num_host_kv_blocks = num_host_kv_blocks
    const.capture_config.num_host_act_blocks = num_host_act_blocks
    const.capture_config.num_host_kv_blocks = num_host_kv_blocks

    host_act_cache_size = num_host_act_blocks * const.act_cache_block_size / 2**30
    host_kv_cache_size = num_host_kv_blocks * const.kv_cache_block_size / 2**30

    print(f"# ACT_remain: {const.num_host_act_remain_blocks} blocks")
    print(f"# KV_remain: {const.num_host_kv_remain_blocks} blocks")

    print(f"Allocated host act cache size: {host_act_cache_size:,.2f} GB")
    print(f"Allocated host kv cache size: {host_kv_cache_size:,.2f} GB")
