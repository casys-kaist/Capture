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

from dataclasses import dataclass, field
import math

from vllm.config import CaptureConfig
from vllm.utils import *


class CaptureSparseBlock:
    def __init__(
        self,
        block_id: int = None,
        block_size: int = None,
        num_values: int = None,
        device: Device = None,
        cache_level: CacheLevel = None,
    ):
        self.block_id = block_id
        self.block_size = block_size
        self.num_values: int = num_values
        self.device = device
        self.cache_level = cache_level

    def append(self, num_values: int):
        assert self.num_values + num_values <= self.block_size
        self.num_values += num_values

    def is_full(self):
        return self.num_values == self.block_size

    def free(self):
        self.num_values = 0


class CaptureSparseBlockTable:
    def __init__(self):
        self._blocks: list[CaptureSparseBlock] = []
        self.num_rows = 0

    def append_block(self, block: CaptureSparseBlock):
        self._blocks.append(block)

    def append_rows(self, num_rows: int):
        self.num_rows += num_rows

    def get_last_block(self):
        if len(self._blocks) == 0:
            return None
        return self._blocks[-1]

    def get_block_ids(self):
        return [block.block_id for block in self._blocks]

    def free(
        self,
        gpu_allocator: "CaptureSparseBlockAllocator",
        host_allocator: "CaptureSparseBlockAllocator",
    ):
        for block in self._blocks:
            block.free()
            if block.device == Device.GPU:
                gpu_allocator._blocks.append(block)
            else:
                host_allocator._blocks.append(block)
        self._blocks = []
        self.num_rows = 0


class CaptureSparseBlockAllocator:
    def __init__(
        self, block_size: int, num_blocks: int, device: Device, cache_level: CacheLevel
    ):
        self._blocks: list[CaptureSparseBlock] = []
        self.block_size = block_size
        self.num_blocks = num_blocks

        for block_id in range(num_blocks):
            block = CaptureSparseBlock(block_id, block_size, 0, device, cache_level)
            self._blocks.append(block)

    def has_free_block(self):
        return len(self._blocks) > 0

    def get_num_free_blocks(self):
        return len(self._blocks)

    def allocate(self) -> CaptureSparseBlock:
        block = self._blocks.pop(0)
        return block

    def get_block_ids(self):
        return [block.block_id for block in self._blocks]


@dataclass
class CaptureSparseBlockAllocResult:
    cache_level: CacheLevel
    block_id: int
    start_idx: int
    append_size: int
    is_full_append: int  # Whether to do full copy as much as sp block size.


class CaptureSparseBlockUnifiedAllocator:
    def __init__(self, capture_config: CaptureConfig):
        self.block_size = capture_config.sp_cache_block_size
        self.gpu_allocator = CaptureSparseBlockAllocator(
            capture_config.sp_cache_block_size,
            capture_config.num_gpu_sp_blocks,
            Device.GPU,
            CacheLevel.GPU_I_CACHE,
        )
        self.host_allocator = CaptureSparseBlockAllocator(
            capture_config.sp_cache_block_size,
            capture_config.num_host_sp_blocks,
            Device.CPU,
            CacheLevel.HOST_I_CACHE,
        )

    def allocate(
        self, block_table: CaptureSparseBlockTable, num_values: int, num_new_rows: int
    ) -> list[CaptureSparseBlockAllocResult]:
        # Return as list: block_id and how many to allocate
        # alloc_result := (block_id, start_idx, append_size)
        alloc_results: list[CaptureSparseBlockAllocResult] = []
        num_remain_values = num_values
        last_block = block_table.get_last_block()
        block_table.append_rows(num_new_rows)
        if last_block is not None and not last_block.is_full():
            append_size = min(
                self.block_size - last_block.num_values, num_remain_values
            )
            start_idx = last_block.num_values
            last_block.append(append_size)
            alloc_result = CaptureSparseBlockAllocResult(
                last_block.cache_level,
                last_block.block_id,
                start_idx,
                append_size,
                is_full_append=False,
            )
            alloc_results.append(alloc_result)
            num_remain_values -= append_size
            if num_remain_values == 0:
                return alloc_results

        allocator: CaptureSparseBlockAllocator = self.gpu_allocator
        num_required_blocks = math.ceil(num_remain_values / float(self.block_size))
        assert (
            num_required_blocks
            <= self.gpu_allocator.get_num_free_blocks()
            + self.host_allocator.get_num_free_blocks()
        )
        for i in range(num_required_blocks):
            assert num_remain_values > 0
            block = allocator.allocate()
            append_size = min(num_remain_values, self.block_size)
            block.append(append_size)
            is_full_append = append_size == self.block_size
            alloc_result = CaptureSparseBlockAllocResult(
                block.cache_level,
                block.block_id,
                0,
                append_size,
                is_full_append=is_full_append,
            )
            alloc_results.append(alloc_result)
            num_remain_values -= self.block_size
            block_table.append_block(block)

            if allocator is self.gpu_allocator and not allocator.has_free_block():
                allocator = self.host_allocator
            elif allocator is self.host_allocator and not allocator.has_free_block():
                # Situation where even host is insufficient should not occur.
                raise Exception("No free blocks")

        return alloc_results

    def free(self, block_table: CaptureSparseBlockTable):
        block_table.free(self.gpu_allocator, self.host_allocator)


class CaptureSparseBlockManager:
    def __init__(self, capture_config: CaptureConfig):
        self.block_size = capture_config.sp_cache_block_size
        self.allocator = CaptureSparseBlockUnifiedAllocator(capture_config)
        self.block_tables: dict[int, CaptureSparseBlockTable] = {}

    def allocate(self, sid: int, num_values: int, num_new_rows: int):
        if sid not in self.block_tables:
            self.block_tables[sid] = CaptureSparseBlockTable()

        return self.allocator.allocate(self.block_tables[sid], num_values, num_new_rows)

    def free(self, sid: int):
        self.allocator.free(self.block_tables[sid])
        del self.block_tables[sid]

    def has_sp_blocks(self, sid: int):
        return sid in self.block_tables

    def get_block_table(self, sid: int):
        return self.block_tables[sid]
