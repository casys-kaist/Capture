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
import enum
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from typing import Union
from vllm._internal import BaseSingleTon

from vllm.config import ModelConfig, ParallelConfig, CaptureConfig, CacheConfig
from vllm.utils import STR_DTYPE_TO_TORCH_DTYPE, is_pin_memory_available
from vllm.control import *
from vllm.capture_constant import CaptureConstant

logger = init_logger(__name__)


def _get_dtype_size(dtype: torch.dtype) -> int:
    return torch.tensor([], dtype=dtype).element_size()


class CaptureBufferType(enum.Enum):
    ACT = enum.auto()
    KV = enum.auto()
    SPARSE_VALUE = enum.auto()
    SPARSE_INDEX = enum.auto()


class CaptureBuffer(ABC):
    def __init__(
        self,
        block_size: int,
        buffer_type: CaptureBufferType,
        dtype: torch.dtype,
        device: Union[torch.device, str],
        num_tokens: int = None,
        num_blocks: int = None,
    ):
        assert (num_tokens is not None) or (
            num_blocks is not None
        ), "Either num_tokens or num_blocks must be provided"

        if num_blocks is None:
            self.num_tokens = num_tokens
            self.num_blocks = (num_tokens + block_size - 1) // block_size

        else:
            self.num_tokens = num_blocks * block_size
            self.num_blocks = num_blocks

        self.block_size = block_size
        self.buffer_type = buffer_type
        self.dtype = dtype
        self.device = device

        self.event: torch.cuda.Event = None
        self._tensor: torch.Tensor = None

        # Need to change this when sparse buffer is added.
        self.hidden_size = CaptureConstant().hidden_size

        if buffer_type == CaptureBufferType.ACT:
            self.shape = CaptureConstant().get_act_cache_shape(
                self.num_blocks, self.hidden_size
            )

        elif buffer_type == CaptureBufferType.KV:
            self.shape = CaptureConstant().get_kv_cache_shape(
                self.num_blocks, self.hidden_size
            )

        if self.num_blocks == 0:
            return

        self.allocate(self.shape, device, dtype)

    @property
    def tensor(self) -> torch.Tensor:
        return self._tensor

    @property
    def size(self) -> torch.Tensor:
        # Return in bytes
        return self._tensor.element_size() * self._tensor.numel()

    def has_tensor(self) -> bool:
        return self._tensor is not None

    def allocate(self, shape, device, dtype) -> None:
        pin_memory = True if device == "cpu" else False
        self._tensor = torch.zeros(
            shape, device=device, dtype=dtype, pin_memory=pin_memory
        )
        # if pin_memory:
        #     print("dtype_size:", _get_dtype_size(dtype))
        #     print(
        #         f"pin memory alloc: {shape} ({self._tensor.numel() * self._tensor.element_size() / float(2**30):,.2f} GB)"
        #     )


class LoadBuffer(CaptureBuffer):
    def __init__(
        self,
        buffer_type: CaptureBufferType,
        dtype: torch.dtype,
        device: Union[torch.device, str],
        is_kv_buf: bool = False,
    ):
        # self.num_tokens = CaptureConstant().max_num_load_tokens
        const = CaptureConstant()
        if is_kv_buf:
            self.num_tokens = (
                const.max_num_load_act_tokens + const.max_num_load_kv_tokens
            )
        else:
            if buffer_type == CaptureBufferType.ACT:
                self.num_tokens = const.max_num_load_act_tokens
            elif buffer_type == CaptureBufferType.KV:
                self.num_tokens = const.max_num_load_kv_tokens

        self.block_size = CaptureConstant().block_size
        super().__init__(
            block_size=self.block_size,
            buffer_type=buffer_type,
            dtype=dtype,
            device=device,
            num_tokens=self.num_tokens,
        )


class StoreBuffer(CaptureBuffer):
    def __init__(
        self,
        buffer_type: CaptureBufferType,
        dtype: torch.dtype,
        device: Union[torch.device, str],
    ):
        # self.num_tokens = CaptureConstant().max_num_prefill_tokens
        if buffer_type == CaptureBufferType.ACT:
            self.num_tokens = CaptureConstant().max_num_store_act_tokens
        elif buffer_type == CaptureBufferType.KV:
            self.num_tokens = CaptureConstant().max_num_store_kv_tokens
        self.block_size = CaptureConstant().block_size
        super().__init__(
            block_size=self.block_size,
            buffer_type=buffer_type,
            dtype=dtype,
            device=device,
            num_tokens=self.num_tokens,
        )


class KVCache(CaptureBuffer):
    def __init__(
        self,
        dtype: torch.dtype,
        device: Union[torch.device, str],
    ):
        if device == "cpu":
            self.num_blocks = CaptureConstant().capture_config.num_host_kv_blocks
        else:
            self.num_blocks = CaptureConstant().capture_config.num_gpu_kv_blocks

        super().__init__(
            block_size=CaptureConstant().block_size,
            buffer_type=CaptureBufferType.KV,
            dtype=dtype,
            device=device,
            num_blocks=self.num_blocks,
        )


class ActCache(CaptureBuffer):
    def __init__(
        self,
        dtype: torch.dtype,
        device: Union[torch.device, str],
    ):
        if device == "cpu":
            self.num_blocks = CaptureConstant().capture_config.num_host_act_blocks
        else:
            self.num_blocks = CaptureConstant().capture_config.num_gpu_act_blocks

        super().__init__(
            block_size=CaptureConstant().block_size,
            buffer_type=CaptureBufferType.ACT,
            dtype=dtype,
            device=device,
            num_blocks=self.num_blocks,
        )


@dataclass
class CaptureMemory:
    gpu_act_caches: list[ActCache] = field(default_factory=list)
    gpu_kv_caches: list[KVCache] = field(default_factory=list)
    host_act_caches: list[ActCache] = field(default_factory=list)
    host_kv_caches: list[KVCache] = field(default_factory=list)

    gpu_load_bufs: list[LoadBuffer] = field(default_factory=list)
    gpu_load_act_bufs: list[LoadBuffer] = field(default_factory=list)
    gpu_load_kv_bufs: list[LoadBuffer] = field(default_factory=list)

    gpu_store_bufs: list[StoreBuffer] = field(default_factory=list)
    gpu_store_act_bufs: list[StoreBuffer] = field(default_factory=list)
    gpu_store_kv_bufs: list[StoreBuffer] = field(default_factory=list)

    host_store_bufs: list[StoreBuffer] = field(default_factory=list)
    host_store_act_bufs: list[StoreBuffer] = field(default_factory=list)
    host_store_kv_bufs: list[StoreBuffer] = field(default_factory=list)

    gpu_kv_buf: LoadBuffer = None  # Same shape as LoadBuffer. (formerly recompute_buf)

    def has_gpu_kv_cache(self):
        return self.gpu_kv_caches[0].has_tensor()

    def has_gpu_act_cache(self):
        return self.gpu_act_caches[0].has_tensor()

    def has_host_kv_cache(self):
        return self.host_kv_caches[0].has_tensor()

    def has_host_act_cache(self):
        return self.host_act_caches[0].has_tensor()

    def has_gpu_load_buf(self):
        return self.gpu_load_bufs[0].has_tensor()

    def has_gpu_load_act_buf(self):
        return self.gpu_load_act_bufs[0].has_tensor()

    def has_gpu_load_kv_buf(self):
        return self.gpu_load_kv_bufs[0].has_tensor()

    def has_gpu_store_buf(self):
        return self.gpu_store_bufs[0].has_tensor()

    def has_gpu_store_act_buf(self):
        return self.gpu_store_act_bufs[0].has_tensor()

    def has_gpu_store_kv_buf(self):
        return self.gpu_store_kv_bufs[0].has_tensor()

    def has_host_store_buf(self):
        return self.host_store_bufs[0].has_tensor()

    def has_host_store_act_buf(self):
        return self.host_store_act_bufs[0].has_tensor()

    def has_host_store_kv_buf(self):
        return self.host_store_kv_bufs[0].has_tensor()

    def has_gpu_kv_buf(self):
        return self.gpu_kv_buf.has_tensor()

    def print_info_alloc_status(self):
        ctrl = KVControl()
        num_layers = CaptureConstant().num_layers
        logger.info(
            f"{Colors.GREEN}[CacheEngine allocation (num_layers={CaptureConstant().num_layers})]{Colors.RESET}"
        )

        if self.has_gpu_kv_cache():
            gpu_kv_cache_size = self.gpu_kv_caches[0].size * num_layers
            ctrl.info(
                f"GPU KV cache: {self.gpu_kv_caches[0].shape} ({gpu_kv_cache_size / 1024 / 1024 / 1024:,.2f} GB)"
            )
        if self.has_gpu_act_cache():
            gpu_act_cache_size = self.gpu_act_caches[0].size * num_layers
            ctrl.info(
                f"GPU ACT cache: {self.gpu_act_caches[0].shape} ({gpu_act_cache_size / 1024 / 1024 / 1024:,.2f} GB)"
            )
        if self.has_host_kv_cache():
            host_kv_cache_size = self.host_kv_caches[0].size * num_layers
            ctrl.info(
                f"Host KV cache: {self.host_kv_caches[0].shape} ({host_kv_cache_size / 1024 / 1024 / 1024:,.2f} GB)"
            )
        if self.has_host_act_cache():
            host_act_cache_size = self.host_act_caches[0].size * num_layers
            ctrl.info(
                f"Host ACT cache: {self.host_act_caches[0].shape} ({host_act_cache_size / 1024 / 1024 / 1024:,.2f} GB)"
            )
        if self.has_gpu_load_act_buf():
            ctrl.info(f"GPU load act buffer: {self.gpu_load_act_bufs[0].shape}")
        if self.has_gpu_load_kv_buf():
            ctrl.info(f"GPU load kv buffer: {self.gpu_load_kv_bufs[0].shape}")
        if self.has_gpu_store_act_buf():
            ctrl.info(f"GPU store act buffer: {self.gpu_store_act_bufs[0].shape}")
        if self.has_gpu_store_kv_buf():
            ctrl.info(f"GPU store kv buffer: {self.gpu_store_kv_bufs[0].shape}")
        if self.has_host_store_act_buf():
            ctrl.info(f"Host store act buffer: {self.host_store_act_bufs[0].shape}")
        if self.has_host_store_kv_buf():
            ctrl.info(f"Host store kv buffer: {self.host_store_kv_bufs[0].shape}")
        if self.has_gpu_kv_buf():
            ctrl.info(f"GPU KV buffer: {self.gpu_kv_buf.shape}")

        ctrl.info()

    def get_gpu_load_buf(self, cycle: int, is_act: bool = False):
        if is_act:
            return self.get_gpu_load_act_buf(cycle)
        else:
            return self.get_gpu_load_kv_buf(cycle)
        # return self.gpu_load_bufs[cycle % 2]

    def get_gpu_load_act_buf(self, cycle: int):
        return self.gpu_load_act_bufs[cycle % 2]

    def get_gpu_load_kv_buf(self, cycle: int):
        return self.gpu_load_kv_bufs[cycle % 2]

    def get_gpu_store_buf(self, cycle: int, is_act: bool = False):
        if is_act:
            return self.get_gpu_store_act_buf(cycle)
        else:
            return self.get_gpu_store_kv_buf(cycle)
        # return self.gpu_store_bufs[cycle % 2]

    def get_gpu_store_act_buf(self, cycle: int):
        return self.gpu_store_act_bufs[cycle % 2]

    def get_gpu_store_kv_buf(self, cycle: int):
        return self.gpu_store_kv_bufs[cycle % 2]

    def get_host_store_buf(self, cycle: int, is_act: bool = False):
        if is_act:
            return self.get_host_store_act_buf(cycle)
        else:
            return self.get_host_store_kv_buf(cycle)
        # return self.host_store_bufs[cycle % 2]

    def get_host_store_act_buf(self, cycle: int):
        return self.host_store_act_bufs[cycle % 2]

    def get_host_store_kv_buf(self, cycle: int):
        return self.host_store_kv_bufs[cycle % 2]

    def get_kv_buf(self):
        return self.gpu_kv_buf


class CaptureMemoryFactory:
    @staticmethod
    def create() -> CaptureMemory:
        cm = CaptureMemory()
        const = CaptureConstant()
        num_layers = const.num_layers
        cache_dtype = const.cache_dtype
        buf_type = CaptureBufferType.KV
        if const.flag_turn_on_icache:
            buf_type = CaptureBufferType.ACT

        # flag_turn_on_icache -> Create gpu_load_act_buf
        # num_host_kv_blocks > 0 - > Create gpu_load_kv_buf
        flag_create_ldst_act_buf = const.flag_turn_on_icache
        flag_create_ldst_kv_buf = const.capture_config.num_host_kv_blocks > 0

        # Organize cache options for hyperparameters here
        if not const.capture_config.flag_turn_on_icache:
            const.capture_config.num_gpu_act_blocks = 0
            const.capture_config.num_host_act_blocks = 0

        if const.capture_config.flag_no_gpu_cache:
            const.capture_config.num_gpu_act_blocks = 0
            const.capture_config.num_gpu_kv_blocks = 0

        if not const.capture_config.flag_compression:
            const.capture_config.num_gpu_sp_blocks = 0
            const.capture_config.num_host_sp_blocks = 0
            const.capture_config.num_gpu_sp_buf_blocks = 0
            const.capture_config.num_host_sp_buf_blocks = 0

        # Allocate gpu_act_caches
        for i in tqdm(range(num_layers), desc="Allocating gpu_act_caches"):
            gpu_act_cache = ActCache(cache_dtype, "cuda")
            cm.gpu_act_caches.append(gpu_act_cache)

        # Allocate gpu_kv_caches
        for i in tqdm(range(num_layers), desc="Allocating gpu_kv_caches"):
            gpu_kv_cache = KVCache(cache_dtype, "cuda")
            cm.gpu_kv_caches.append(gpu_kv_cache)

        # Allocate host_act_caches
        for i in tqdm(range(num_layers), desc="Allocating host_act_caches"):
            host_act_cache = ActCache(cache_dtype, "cpu")
            cm.host_act_caches.append(host_act_cache)

        # Allocate host_kv_caches
        for i in tqdm(range(num_layers), desc="Allocating host_kv_caches"):
            host_kv_cache = KVCache(cache_dtype, "cpu")
            cm.host_kv_caches.append(host_kv_cache)

        # Allocate gpu_load_bufs
        for i in range(2):  # double buffering
            # gpu_load_buf = LoadBuffer(buf_type, cache_dtype, "cuda")
            # cm.gpu_load_bufs.append(gpu_load_buf)

            # if flag_create_ldst_act_buf:
            #     gpu_load_act_buf = LoadBuffer(
            #         CaptureBufferType.ACT, cache_dtype, "cuda"
            #     )
            #     cm.gpu_load_act_bufs.append(gpu_load_act_buf)
            # else:
            #     cm.gpu_load_act_bufs.append(None)

            # if flag_create_ldst_kv_buf:
            #     gpu_load_kv_buf = LoadBuffer(CaptureBufferType.KV, cache_dtype, "cuda")
            #     cm.gpu_load_kv_bufs.append(gpu_load_kv_buf)
            # else:
            #     cm.gpu_load_kv_bufs.append(None)

            gpu_load_act_buf = LoadBuffer(CaptureBufferType.ACT, cache_dtype, "cuda")
            cm.gpu_load_act_bufs.append(gpu_load_act_buf)

            gpu_load_kv_buf = LoadBuffer(CaptureBufferType.KV, cache_dtype, "cuda")
            cm.gpu_load_kv_bufs.append(gpu_load_kv_buf)

        # Allocate gpu_store_bufs
        for i in range(2):
            # gpu_store_buf = StoreBuffer(buf_type, cache_dtype, "cuda")
            # cm.gpu_store_bufs.append(gpu_store_buf)

            # if flag_create_ldst_act_buf:
            #     gpu_store_act_buf = StoreBuffer(
            #         CaptureBufferType.ACT, cache_dtype, "cuda"
            #     )
            #     cm.gpu_store_act_bufs.append(gpu_store_act_buf)
            # else:
            #     cm.gpu_store_act_bufs.append(None)

            # if flag_create_ldst_kv_buf:
            #     gpu_store_kv_buf = StoreBuffer(
            #         CaptureBufferType.KV, cache_dtype, "cuda"
            #     )
            #     cm.gpu_store_kv_bufs.append(gpu_store_kv_buf)
            # else:
            #     cm.gpu_store_kv_bufs.append(None)

            gpu_store_act_buf = StoreBuffer(CaptureBufferType.ACT, cache_dtype, "cuda")
            cm.gpu_store_act_bufs.append(gpu_store_act_buf)

            gpu_store_kv_buf = StoreBuffer(CaptureBufferType.KV, cache_dtype, "cuda")
            cm.gpu_store_kv_bufs.append(gpu_store_kv_buf)

        # Allocate host_store_bufs
        for i in range(2):
            # host_store_buf = StoreBuffer(buf_type, cache_dtype, "cpu")
            # cm.host_store_bufs.append(host_store_buf)

            # if flag_create_ldst_act_buf:
            #     host_store_act_buf = StoreBuffer(
            #         CaptureBufferType.ACT, cache_dtype, "cpu"
            #     )
            #     cm.host_store_act_bufs.append(host_store_act_buf)
            # else:
            #     cm.host_store_act_bufs.append(None)

            # if flag_create_ldst_kv_buf:
            #     host_store_kv_buf = StoreBuffer(
            #         CaptureBufferType.KV, cache_dtype, "cpu"
            #     )
            #     cm.host_store_kv_bufs.append(host_store_kv_buf)
            # else:
            #     cm.host_store_kv_bufs.append(None)
            host_store_act_buf = StoreBuffer(CaptureBufferType.ACT, cache_dtype, "cpu")
            cm.host_store_act_bufs.append(host_store_act_buf)

            host_store_kv_buf = StoreBuffer(CaptureBufferType.KV, cache_dtype, "cpu")
            cm.host_store_kv_bufs.append(host_store_kv_buf)

        # Allocate gpu_kv_buf (formerly recompute_buf)
        cm.gpu_kv_buf = LoadBuffer(
            CaptureBufferType.KV, cache_dtype, "cuda", is_kv_buf=True
        )

        return cm

    @staticmethod
    def create_dummy():
        dummy_cache = [None] * CaptureConstant().num_layers
        cm = CaptureMemory(
            gpu_act_caches=dummy_cache,
            gpu_kv_caches=dummy_cache,
            host_act_caches=dummy_cache,
            host_kv_caches=dummy_cache,
            gpu_load_bufs=dummy_cache,
            gpu_store_bufs=dummy_cache,
            host_store_bufs=dummy_cache,
            gpu_kv_buf=None,
        )
        return cm
