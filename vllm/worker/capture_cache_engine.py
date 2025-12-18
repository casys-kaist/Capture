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

"""CacheEngine class for managing the KV cache."""

from typing import Optional

import torch
import math

from vllm.attention import get_attn_backend
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, CaptureConfig
from vllm.logger import init_logger
from vllm.utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    is_pin_memory_available,
    _get_dtype_size,
)
from vllm.worker.cache_engine import CacheEngine
from vllm.kvcontrol import *
from vllm.control import *
from vllm.capture_memory import *
from vllm.capture_constant import *

logger = init_logger(__name__)


class CaptureCacheEngine(CacheEngine):
    """Manages the KV cache.

    This class is responsible for initializing and managing the GPU and CPU KV
    caches. It also provides methods for performing KV cache operations, such
    as swapping and copying.
    """

    def __init__(
        self,
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        capture_config: CaptureConfig,
    ) -> None:
        self.cache_config = cache_config
        self.model_config = model_config
        self.parallel_config = parallel_config
        self.capture_config = capture_config
        self.num_layers = model_config.get_num_layers(parallel_config)

        if cache_config.cache_dtype == "auto":
            self.dtype = model_config.dtype
        else:
            self.dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        const = CaptureConstant()

        if const.flag_host_mem_constraint:
            if const.flag_mixed_attn_cache:
                determine_host_mem_cache_with_mixed_cache()
            else:
                determine_host_mem_cache()

        ctrl = KVControl()

        if const.flag_allocate_by_balance and (
            const.num_act_cache_block + const.num_kv_cache_block != 0
        ):
            const.ratio_act_cache = const.num_act_cache_block / float(
                const.num_act_cache_block + const.num_kv_cache_block
            )
            const.ratio_act_cache_remain = const.num_host_act_remain_blocks / float(
                const.num_host_act_remain_blocks + const.num_host_kv_remain_blocks
            )  # ACT_remain : KV_remain
        else:
            const.ratio_act_cache = 0
            const.ratio_act_cache_remain = 0

        const.print_cache_alloc_status()

        # num_recompute_tokens = (
        #     const.num_host_act_blocks + const.capture_config.num_gpu_act_blocks
        # ) * const.block_size
        # num_load_kv_tokens = const.num_host_kv_blocks * const.block_size

        # ctrl.info()
        # ctrl.infowc(
        #     Colors.GREEN,
        #     "[Host KV/ACT cache size estimation (capture_cache_engine.py)]",
        # )
        # ctrl.info(f"total host_mem_size_GB: {const.host_mem_size_GB:,.2f}")
        # ctrl.info(f"host_wgt_size: {const.host_wgt_size / 2**30:,.2f} GB")
        # ctrl.info(f"flag_mixed_attn_cache: {const.flag_mixed_attn_cache}")
        # ctrl.info(f"flag_alpha_is_act: {const.flag_alpha_is_act}")
        # ctrl.info(f"num_alpha_blocks: {const.num_alpha_blocks:,} blocks")
        # ctrl.info(
        #     f"num_gpu_act_blocks: {const.capture_config.num_gpu_act_blocks * const.block_size:,} tokens"
        # )
        # ctrl.info(
        #     f"num_host_act_blocks: {const.num_host_act_blocks:} blocks ({const.host_act_cache_size / 2**30:,.2f} GB)"
        # )
        # ctrl.info(
        #     f"num_host_kv_blocks: {const.num_host_kv_blocks:} blocks ({const.host_kv_cache_size / 2**30:,.2f} GB)"
        # )
        # ctrl.info()
        # ctrl.info(f"num_recompute_tokens: {num_recompute_tokens:,} tokens")
        # ctrl.info(f"num_load_kv_tokens: {num_load_kv_tokens:,} tokens")
        # ctrl.info()

        self.cm: CaptureMemory = CaptureMemoryFactory.create()
        self.cm.print_info_alloc_status()

    def __old_init__(
        self,
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        capture_config: CaptureConfig,
    ) -> None:
        self.cache_config = cache_config
        self.model_config = model_config
        self.parallel_config = parallel_config
        self.capture_config = capture_config

        # TODO: When compression is on, adjust head_size and backup original head_size.
        self.kv_head_size = model_config.get_head_size()
        self.i_head_size = model_config.get_head_size()  # compressed head size
        self.num_layers = model_config.get_num_layers(parallel_config)
        self.num_kv_heads = model_config.get_num_kv_heads(parallel_config)

        self.block_size = cache_config.block_size
        self.sm_cache_block_size = capture_config.sp_cache_block_size
        self.num_gpu_kv_blocks = capture_config.num_gpu_kv_blocks
        self.num_gpu_i_blocks = capture_config.num_gpu_act_blocks
        self.num_host_kv_blocks = capture_config.num_host_kv_blocks
        self.num_host_i_blocks = capture_config.num_host_act_blocks
        self.num_host_sm_blocks = capture_config.num_host_sp_blocks
        self.max_num_sbuf_blocks = capture_config.max_num_sbuf_blocks
        self.max_num_requests = capture_config.max_num_requests
        self.max_num_mb_requests = capture_config.max_num_mb_requests
        self.using_host_da_cache = False  # direct-access cache

        if cache_config.cache_dtype == "auto":
            self.dtype = model_config.dtype
        else:
            self.dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        # Get attention backend.
        # TODO: flashattn doesn't support compressed head size. Switch to xformers.
        self.attn_backend = get_attn_backend(
            model_config.get_num_attention_heads(parallel_config),
            self.kv_head_size,
            self.num_kv_heads,
            model_config.get_sliding_window(),
            model_config.dtype,
            cache_config.cache_dtype,
            self.block_size,
        )

        # Initialize the cache.
        flag_compression = self.capture_config.flag_compression
        flag_turn_on_icache = self.capture_config.flag_turn_on_icache
        self.gpu_kv_cache = self._allocate_kv_cache(self.num_gpu_kv_blocks, "cuda")
        self.gpu_i_cache = self._allocate_i_cache(self.num_gpu_i_blocks, "cuda")
        self.host_kv_cache = self._allocate_kv_cache(self.num_host_kv_blocks, "cpu")
        self.host_i_cache = self._allocate_i_cache(
            self.num_host_i_blocks, "cpu", is_comp=flag_compression
        )
        self.host_smv_cache = None
        self.host_smi_cache = None
        self.host_ro_cache = None

        if flag_compression:
            self.host_smv_cache = self._allocate_sm_cache(
                self.num_host_sm_blocks, "cpu", is_value=True
            )  # sparse matrix values
            self.host_smi_cache = self._allocate_sm_cache(
                self.num_host_sm_blocks, "cpu", is_value=False
            )  # sparse matrix indices
            self.host_ro_cache = self._allocate_row_offset_cache(
                self.max_num_requests, self.model_config.max_model_len, "cpu"
            )

        ctrl = KVControl()
        logger.info(
            f"{Colors.GREEN}[CacheEngine allocation (num_layers={self.num_layers})]{Colors.RESET}"
        )
        if self.num_gpu_kv_blocks > 0:
            ctrl.info(f"GPU KV cache: {self.gpu_kv_cache[0].shape}")
        if self.num_gpu_i_blocks > 0:
            ctrl.info(f"GPU I cache: {self.gpu_i_cache[0].shape}")
        if self.num_host_kv_blocks > 0:
            ctrl.info(f"Host KV cache: {self.host_kv_cache[0].shape}")
        if self.num_host_i_blocks > 0:
            ctrl.info(f"Host I cache: {self.host_i_cache[0].shape}")

        if self.capture_config.flag_compression:
            ctrl.info(f"Host SM value cache: {self.host_smv_cache[0].shape}")
            ctrl.info(f"Host SM index cache: {self.host_smi_cache[0].shape}")
            ctrl.info(f"Host RO cache: {self.host_ro_cache[0].shape}")

        # Number of sbuf blocks (used with sm_cache_block_size)
        self.num_gpu_sp_buf_blocks: int = 0
        self.num_host_sp_buf_blocks: int = 0
        if self.capture_config.flag_compression:
            # Automatically set gpu and host sp buf sizes
            density: float = self.capture_config.density
            max_num_batching_tokens = self.capture_config.max_num_prefill_tokens
            max_num_recompute_tokens = self.capture_config.max_num_load_tokens
            hidden_size = self.model_config.get_hidden_size()

            # host is buffer for store, gpu is buffer for load.
            num_gpu_sbuf_size = math.ceil(
                max_num_recompute_tokens * hidden_size * density
            )
            num_host_sbuf_size = math.ceil(
                max_num_batching_tokens * hidden_size * density
            )

            self.num_gpu_sp_buf_blocks = math.ceil(
                num_gpu_sbuf_size / float(self.sm_cache_block_size)
            )
            self.num_host_sp_buf_blocks = math.ceil(
                num_host_sbuf_size / float(self.sm_cache_block_size)
            )

        self.gpu_load_bufs = None
        self.gpu_store_bufs = None
        self.gpu_decomp_bufs = None
        self.gpu_kv_bufs = None
        self.gpu_smv_bufs = None  # sparse matrix value buffer
        self.gpu_smi_bufs = None  # sparse matrix indices buffer
        self.gpu_ro_bufs = None
        self.host_store_bufs = None
        self.host_smv_bufs = None
        self.host_smi_bufs = None
        self.host_ro_bufs = None

        cond_use_gpu_cp_cache = self.num_gpu_i_blocks > 0
        cond_use_host_cp_cache = (
            self.num_host_i_blocks > 0 or self.num_host_kv_blocks > 0
        ) and not self.using_host_da_cache

        if cond_use_gpu_cp_cache or cond_use_host_cp_cache:
            self.gpu_load_bufs: list[torch.Tensor] = []
            self.gpu_store_bufs: list[torch.Tensor] = []
            self.gpu_decomp_bufs: list[torch.Tensor] = []
            self.gpu_kv_bufs: list[torch.Tensor] = []
            self.gpu_smv_bufs: list[torch.Tensor] = []
            self.gpu_smi_bufs: list[torch.Tensor] = []
            self.gpu_ro_bufs: list[torch.Tensor] = []
            self.host_store_bufs: list[torch.Tensor] = []  # for save
            self.host_smv_bufs: list[torch.Tensor] = []  # for save
            self.host_smi_bufs: list[torch.Tensor] = []  # for save
            self.host_ro_bufs: list[torch.Tensor] = []  # for save

            # TODO: When offloading KV, num_recompute_token must be > 0.
            num_load_buf_blocks = math.ceil(
                capture_config.max_num_load_tokens / float(self.block_size)
            )
            num_store_buf_blocks = math.ceil(
                capture_config.max_num_prefill_tokens / float(self.block_size)
            )

            # For double-buffering, 2x buffer is allocated.
            for i in range(2):
                if capture_config.flag_turn_on_icache:
                    load_buf = self._allocate_i_cache(
                        num_load_buf_blocks,
                        "cuda",
                        is_buffer=True,
                        is_comp=flag_compression,
                    )
                    store_buf = self._allocate_i_cache(
                        num_store_buf_blocks,
                        "cuda",
                        is_buffer=True,
                        is_comp=flag_compression,
                    )
                    host_store_buf = self._allocate_i_cache(
                        num_store_buf_blocks,
                        "cpu",
                        is_buffer=True,
                        is_comp=flag_compression,
                    )
                else:
                    load_buf = self._allocate_kv_cache(
                        num_load_buf_blocks, "cuda", is_buffer=True
                    )
                    store_buf = self._allocate_kv_cache(
                        num_store_buf_blocks, "cuda", is_buffer=True
                    )
                    host_store_buf = self._allocate_kv_cache(
                        num_load_buf_blocks, "cpu", is_buffer=True
                    )

                self.gpu_load_bufs.append(load_buf)
                self.gpu_store_bufs.append(store_buf)
                self.host_store_bufs.append(host_store_buf)

                if flag_compression:
                    # Buffer for decompression
                    decomp_buf = self._allocate_i_cache(
                        num_load_buf_blocks, "cuda", is_buffer=True, is_comp=False
                    )
                    self.gpu_decomp_bufs.append(decomp_buf)

                    # For sparse-dense addition, allocate sbuf
                    smv_buf = self._allocate_sm_cache(
                        self.num_gpu_sp_buf_blocks,
                        "cuda",
                        is_value=True,
                        is_buffer=True,
                    )
                    self.gpu_smv_bufs.append(smv_buf)

                    smi_buf = self._allocate_sm_cache(
                        self.num_gpu_sp_buf_blocks,
                        "cuda",
                        is_value=False,
                        is_buffer=True,
                    )
                    self.gpu_smi_bufs.append(smi_buf)

                    row_offset_buf = self._allocate_row_offset_cache(
                        self.max_num_mb_requests,
                        self.model_config.max_model_len,
                        "cuda",
                        is_buffer=True,
                    )
                    self.gpu_ro_bufs.append(row_offset_buf)

                    host_smv_buf = self._allocate_sm_cache(
                        self.num_host_sp_buf_blocks,
                        "cpu",
                        is_value=True,
                        is_buffer=True,
                    )
                    self.host_smv_bufs.append(host_smv_buf)

                    host_smi_buf = self._allocate_sm_cache(
                        self.num_host_sp_buf_blocks,
                        "cpu",
                        is_value=False,
                        is_buffer=True,
                    )
                    self.host_smi_bufs.append(host_smi_buf)

                else:
                    # If flag_compression is not enabled, put None.
                    self.gpu_decomp_bufs.append(None)
                    self.gpu_smv_bufs.append(None)
                    self.gpu_smi_bufs.append(None)
                    self.gpu_ro_bufs.append(None)
                    self.host_smv_bufs.append(None)
                    self.host_smi_bufs.append(None)
                    self.host_ro_bufs.append(None)

                # Determine number of recompute bufs here
                if i == 0:
                    # TODO: In KV only mode, need 2 recompute bufs
                    kv_buf = self._allocate_kv_cache(
                        num_load_buf_blocks, "cuda", is_buffer=True
                    )
                    self.gpu_kv_bufs.append(kv_buf)

            ctrl.info(f"GPU load buf (2x): {self.gpu_load_bufs[0].shape}")
            ctrl.info(f"GPU store buf (2x): {self.gpu_store_bufs[0].shape}")
            ctrl.info(f"GPU kv buf: {self.gpu_kv_bufs[0][0].shape}")
            ctrl.info(f"Host store buf (2x): {self.host_store_bufs[0].shape}")

            if self.capture_config.flag_compression:
                ctrl.info(f"GPU smv buf (2x): {self.gpu_smv_bufs[0].shape}")
                ctrl.info(f"GPU smi buf (2x): {self.gpu_smi_bufs[0].shape}")
                ctrl.info(f"GPU row offset buf (2x): {self.gpu_ro_bufs[0].shape}")

        print()

    def _allocate_kv_cache(
        self,
        num_blocks: int,
        device: str,
        is_buffer: bool = False,
        is_shared: bool = False,
    ) -> Union[list[torch.Tensor], torch.Tensor]:
        """Allocates KV cache on the specified device."""
        if num_blocks == 0:
            return [None for _ in range(self.num_layers)]

        kv_cache_shape = self.attn_backend.get_kv_cache_shape(
            num_blocks, self.block_size, self.num_kv_heads, self.kv_head_size
        )
        pin_memory = is_pin_memory_available() if device == "cpu" else False
        kv_cache: list[torch.Tensor] = []

        for _ in range(self.num_layers):
            # flash-attn: num_layers * [2, num_blocks, block_size, num_kv_heads, head_size]
            # xformers: num_layers * [2, num_blocks, block_size * num_kv_heads * head_size]
            kv_cache.append(
                torch.empty(
                    kv_cache_shape,
                    dtype=self.dtype,
                    pin_memory=pin_memory,
                    device=device,
                )
            )

            # if is_shared:
            # kv_cache[-1] = kv_cache[-1].share_memory_()

            if is_buffer:
                # If buffer, allocate for only 1 layer and return
                return kv_cache[0]

        return kv_cache

    def _allocate_i_cache(
        self,
        num_blocks: int,
        device: str,
        is_buffer: bool = False,
        is_shared=False,
        is_comp=False,
    ) -> Union[list[torch.Tensor], torch.Tensor]:
        if num_blocks == 0:
            if is_buffer:
                return None

            return [None for _ in range(self.num_layers)]

        pin_memory = is_pin_memory_available() if device == "cpu" else False
        i_cache: list[torch.Tensor] = []
        for _ in range(self.num_layers):
            # flash-attn: num_layers * [num_blocks, block_size, num_kv_heads, head_size]
            # xformers: num_layers * [num_blocks, block_size * num_kv_heads * head_size]
            if is_comp:
                shape = (num_blocks, self.block_size * HeteroControl().comp_hidden_size)
            else:
                shape = self.attn_backend.get_i_cache_shape(
                    num_blocks, self.block_size, self.num_kv_heads, self.i_head_size
                )

            i_cache.append(
                torch.empty(
                    shape,
                    dtype=self.dtype,
                    pin_memory=pin_memory,
                    device=device,
                )
            )

            # if is_shared:
            # i_cache[-1] = i_cache[-1].share_memory_()

            if is_buffer:
                # If buffer, allocate for only 1 layer and return
                return i_cache[0]

        return i_cache

    def _allocate_sm_cache(
        self,
        num_blocks: int,
        device: str,
        is_value: bool = True,
        is_buffer: bool = False,
        is_shared=False,
    ) -> Union[list[torch.Tensor], torch.Tensor]:
        if num_blocks == 0:
            if is_buffer:
                return None

            return [None for _ in range(self.num_layers)]

        if is_value:
            dtype = torch.int8
        else:
            dtype = torch.uint16

        pin_memory = is_pin_memory_available() if device == "cpu" else False
        sm_cache: list[torch.Tensor] = []
        for _ in range(self.num_layers):
            sm_cache.append(
                torch.empty(
                    self.attn_backend.get_sm_cache_shape(
                        num_blocks, self.sm_cache_block_size
                    ),
                    dtype=dtype,
                    pin_memory=pin_memory,
                    device=device,
                )
            )

            if is_shared:
                sm_cache[-1] = sm_cache[-1].share_memory_()

            if is_buffer:
                return sm_cache[0]

        return sm_cache

    def _allocate_row_offset_cache(
        self,
        num_requests: int,
        max_model_len: int,
        device: str,
        is_buffer: bool = False,
        is_shared=False,
    ):
        if num_requests == 0:
            if is_buffer:
                return None
            return [None for _ in range(self.num_layers)]

        pin_memory = is_pin_memory_available() if device == "cpu" else False
        row_offset_cache: list[torch.Tensor] = []
        for _ in range(self.num_layers):
            row_offset_cache.append(
                torch.empty(
                    (num_requests, max_model_len),
                    dtype=torch.uint16,
                    device=device,
                    pin_memory=pin_memory,
                )
            )

            if is_shared:
                row_offset_cache[-1] = row_offset_cache[-1].share_memory_()

            if is_buffer:
                return row_offset_cache[0]

        return row_offset_cache

    def swap_in(self, src_to_dst: torch.Tensor) -> None:
        raise NotImplementedError

    def swap_out(self, src_to_dst: torch.Tensor) -> None:
        raise NotImplementedError

    def copy(self, src_to_dsts: torch.Tensor) -> None:
        self.attn_backend.copy_blocks(self.gpu_cache, src_to_dsts)

    @staticmethod
    def get_kv_cache_block_size(
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
    ) -> int:
        head_size = model_config.get_head_size()
        num_heads = model_config.get_num_kv_heads(parallel_config)
        num_layers = model_config.get_num_layers(parallel_config)

        key_cache_block = cache_config.block_size * num_heads * head_size
        value_cache_block = key_cache_block
        total = num_layers * (key_cache_block + value_cache_block)
        if cache_config.cache_dtype == "auto":
            dtype = model_config.dtype
        else:
            dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        dtype_size = _get_dtype_size(dtype)
        return dtype_size * total

    @staticmethod
    def get_kv_cache_buf_block_size(
        cache_config: CacheConfig,
        model_config: ModelConfig,
        capture_config: CaptureConfig,
    ) -> int:
        hct = HeteroControl()

        # Multiply by 2 because we need to consider both k and v.
        kv_cache_buf_block_size = 2 * cache_config.block_size * hct.ori_hidden_size
        if cache_config.cache_dtype == "auto":
            dtype = model_config.dtype
        else:
            dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        dtype_size = _get_dtype_size(dtype)
        return dtype_size * kv_cache_buf_block_size

    @staticmethod
    def get_i_cache_block_size(
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        capture_config: CaptureConfig,
    ) -> int:
        # TODO: Implement compression
        head_size = model_config.get_head_size()
        num_heads = model_config.get_num_kv_heads(parallel_config)
        num_layers = model_config.get_num_layers(parallel_config)

        i_cache_block = cache_config.block_size * num_heads * head_size
        total = num_layers * i_cache_block
        if cache_config.cache_dtype == "auto":
            dtype = model_config.dtype
        else:
            dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        dtype_size = _get_dtype_size(dtype)
        return dtype_size * total

    @staticmethod
    def get_i_cache_buf_block_size(
        cache_config: CacheConfig,
        model_config: ModelConfig,
        capture_config: CaptureConfig,
    ) -> tuple[int, int]:
        # Return (ori_i_cache_buf_size, comp_i_cache_buf_size)
        hct = HeteroControl()

        ori_i_cache_buf_block = cache_config.block_size * hct.ori_hidden_size
        comp_i_cache_buf_block = cache_config.block_size * hct.comp_hidden_size
        if cache_config.cache_dtype == "auto":
            dtype = model_config.dtype
        else:
            dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        dtype_size = _get_dtype_size(dtype)
        return dtype_size * ori_i_cache_buf_block, dtype_size * comp_i_cache_buf_block

    @staticmethod
    def get_sm_cache_block_size(
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        capture_config: CaptureConfig,
    ) -> int:
        num_layers = model_config.get_num_layers(parallel_config)
        sm_cache_block = 2 * capture_config.sp_cache_block_size  # 2 is for value and index
        total = num_layers * sm_cache_block
        dtype_size = 1  # sm_cache stores exp as int8
        return dtype_size * total
