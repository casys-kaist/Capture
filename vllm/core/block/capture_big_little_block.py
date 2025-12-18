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

from typing import Union
from vllm.core.block.capture_block import *


@dataclass
class CaptureLargeBlock:
    cache_level: CacheLevel
    block_number: int
    large_block_size: int  # block_size * num_small_blocks
    num_small_blocks: int
    next_small_block_idx: int = 0
    _blocks: list[CaptureBlock] = field(default_factory=list)

    def has_free_small_block(self):
        return self.next_small_block_idx < self.num_small_blocks

    def need_allocate_small_block(self):
        assert self.next_small_block_idx > 0
        return self._blocks[self.next_small_block_idx - 1].num_empty_slots == 0

    def assign_small_blocks(self, blocks: list[CaptureBlock]):
        # Allocate small blocks to LargeBlock for initialization.
        self._blocks = blocks
        self.block_number = blocks[0].block_id

    def allocate_small_block(self, token_ids: list = [], positions: list = []):
        if not self.has_free_small_block():
            raise RuntimeError("Large block is full")

        block = self._blocks[self.next_small_block_idx]
        block.token_ids = token_ids
        block.positions = positions
        self.next_small_block_idx += 1
        return block

    def append_token(self, token_id: int, pos: int):
        assert not self.need_allocate_small_block()
        self._blocks[self.next_small_block_idx - 1].append_token_ids([token_id], [pos])

    def free(self):
        # When freeing, leave the already added large block as is and only clear the contents.
        for i in range(self.num_small_blocks):
            self._blocks[i].free()
        self.next_small_block_idx = 0


class CaptureBigLittleTableAppendTokenResult(enum.Enum):
    NO_ALLOC = enum.auto()
    SMALL_ALLOC = enum.auto()
    LARGE_ALLOC = enum.auto()


@dataclass
class CaptureBigLittleBlockTable:
    _blocks: list[Union[CaptureBlock, CaptureLargeBlock]] = field(default_factory=list)
    _block_mapping: list[int] = field(
        default_factory=list
    )  # small_block_number -> index of _blocks
    _block_table: CaptureBlockTable = (
        None  # BigLittleBlockTable is a wrapper for creating CaptureBlockTable.
    )
    _num_total_small_blocks: int = (
        0  # sum(num_small_blocks) + sum(num_large_blocks) * num_sb_per_lb
    )
    _num_used_small_blocks: int = (
        0  # small_blocks + large_blocks only include the number of used small_blocks
    )
    _num_tokens: int = 0  # Used for block_mapping access.

    def append_small_block(self, block: CaptureBlock):
        # Fill the block with token_id before calling append_block.
        self._blocks.append(block)
        self._block_mapping.append(len(self._blocks) - 1)
        self._block_table.append_block(block)
        self._num_total_small_blocks += 1
        self._num_used_small_blocks += 1
        self._num_tokens += block.num_used_slots

        assert self._num_tokens == self._block_table._num_tokens

    def append_large_block(self, large_block: CaptureLargeBlock):
        # append_large_block doesn't put all small blocks allocated to the current large_block
        # into block_table, but only adds them on-demand as much as token_id is allocated
        # to block_table.
        self._blocks.append(large_block)
        large_block_size = large_block.large_block_size
        self._num_total_small_blocks += large_block_size

        block_mapping = len(self._blocks) - 1
        for _ in range(large_block.large_block_size):
            self._block_mapping.append(block_mapping)

        self._num_used_small_blocks += large_block.next_small_block_idx
        for i in range(large_block.next_small_block_idx):
            block: CaptureBlock = large_block._blocks[i]
            self._block_table.append_block(block)
            self._num_tokens += block.num_used_slots

        assert self._num_tokens == self._block_table._num_tokens

    def can_append_slots(self):
        # 1. If the last block is a small block, cannot append
        # 2. If the last block is a large block, append is possible if small blocks remain.
        last_block: Union[CaptureBlock, CaptureLargeBlock] = self._blocks[-1]
        if isinstance(last_block, CaptureBlock):
            return False

        return last_block.has_free_small_block()

    def append_token(
        self,
        allocator: Optional[CaptureBlockAllocator],
        next_large_block: Optional[CaptureLargeBlock],
        token_id: int,
        pos: int,
    ):
        # WARNING: Since a block is needed to store the KV created in this iteration,
        # if the (_num_tokens + 1)th position is not available,
        # allocate a new block.
        # For example, when appending the 31st token, since the 32nd token is created
        # in this iteration, a block is needed to store the 32nd token.
        # (append_token is executed after token generation in the iteration)

        # [allocation logic]
        # 1. If tokens cannot be added in the current block, allocate a new block.
        # 2. At this time, if the current last block is a large block and has free small blocks, add to that block.
        # 3. If the current last block is a small block, or is large but has no free small blocks, allocate an additional new block.
        # 4. Since we can't know whether the next free block is small or large, receive both small free block allocator and empty large block as parameters.
        # 5. If allocator is not None, allocate a small block; if None, allocate a large block.

        # [append token logic]
        # 1. If block_mapping_idx >= len(self._block_mapping), it means all blocks have been used, so allocate a new block.
        # 2. If block_mapping_idx < len(self._block_mapping), use the block corresponding to block_mapping_idx.
        # 3. If the block corresponding to block_mapping_idx is CaptureBlock, add token to block_table. (At this time, the CaptureBlock pointed to by block_mapping_idx is added to both _block_table and _blocks)
        # 4. If the block corresponding to block_mapping_idx is CaptureLargeBlock, check whether to add a small block in the CaptureLargeBlock corresponding to block_mapping_idx.
        # 5. If a small block needs to be added, add a small block from CaptureLargeBlock and add it to block_table.
        # 6. If a small block doesn't need to be added, add token from CaptureLargeBlock.
        alloc_result: CaptureBigLittleTableAppendTokenResult = None

        small_block_size = KVControl().cache_config.block_size
        block_mapping_idx = self._num_tokens // small_block_size
        if block_mapping_idx >= len(self._block_mapping):
            # Since a new block is always added here,
            if allocator is not None:
                block = allocator.allocate_once([token_id], [pos])
                self.append_small_block(block)
                alloc_result = CaptureBigLittleTableAppendTokenResult.SMALL_ALLOC
                return alloc_result
            else:
                next_large_block.allocate_small_block([token_id], [pos])
                self.append_large_block(next_large_block)
                alloc_result = CaptureBigLittleTableAppendTokenResult.LARGE_ALLOC

                return alloc_result

        alloc_result = CaptureBigLittleTableAppendTokenResult.NO_ALLOC

        block_idx = self._block_mapping[block_mapping_idx]
        last_block = self._blocks[block_idx]

        if isinstance(last_block, CaptureBlock):
            # block_table also contains the CaptureBlock that is in _block.
            self._block_table.append_token(None, token_id, pos)
            self._num_tokens += 1

        else:
            # When adding tokens to a large block, need to check if more small blocks need to be allocated.
            last_block: CaptureLargeBlock
            if last_block.need_allocate_small_block():
                # If a new small block is allocated, it needs to be added to block_table.
                new_small_block = last_block.allocate_small_block([token_id], [pos])
                self._block_table.append_block(new_small_block)
                self._num_used_small_blocks += 1
            else:
                # Small blocks inside last_block are already added to block_table.
                self._block_table.append_token(None, token_id, pos)

            self._num_tokens += 1

        assert self._num_tokens == self._block_table._num_tokens

        return alloc_result

    def get_block_table(self):
        return self._block_table


class CaptureUnifiedBigLittleAllocator:
    def __init__(
        self,
        block_size: int,
        large_block_size: int,
        num_gpu_kv_blocks: int,
        num_gpu_i_blocks: int,
        num_host_kv_blocks: int,
        num_host_i_blocks: int,
    ):
        self.block_size = block_size
        self.large_block_size = large_block_size
        self.num_gpu_kv_blocks = num_gpu_kv_blocks
        self.num_gpu_i_blocks = num_gpu_i_blocks
        self.num_host_kv_blocks = num_host_kv_blocks
        self.num_host_i_blocks = num_host_i_blocks

        self.gpu_kv_block_allocator = CaptureBlockAllocator(
            num_gpu_kv_blocks, block_size, CacheLevel.GPU_KV_CACHE
        )
        self.gpu_i_block_allocator = CaptureBlockAllocator(
            num_gpu_i_blocks, block_size, CacheLevel.GPU_I_CACHE
        )
        self.host_kv_block_allocator = CaptureBlockAllocator(
            num_host_kv_blocks, block_size, CacheLevel.HOST_KV_CACHE
        )
        self.host_i_block_allocator = CaptureBlockAllocator(
            num_host_i_blocks, block_size, CacheLevel.HOST_I_CACHE
        )

        # UnifiedBigLittleAllocator pre-allocates and holds host large blocks.
        # Manages allocated small blocks by grouping them into large blocks.
        self._host_kv_blocks: list[CaptureLargeBlock] = []
        self._host_i_blocks: list[CaptureLargeBlock] = []

        self.num_sb_per_lb: int = large_block_size // block_size
        self.num_total_host_kv_large_blocks: int = (
            num_host_kv_blocks // self.num_sb_per_lb
        )
        self.num_total_host_i_large_blocks: int = (
            num_host_i_blocks // self.num_sb_per_lb
        )

        for i in range(self.num_total_host_kv_large_blocks):
            large_block = CaptureLargeBlock(
                CacheLevel.HOST_KV_CACHE, i, large_block_size, self.num_sb_per_lb
            )
            small_blocks: list[CaptureBlock] = []
            for j in range(self.num_sb_per_lb):
                block: CaptureBlock = self.host_kv_block_allocator.allocate_once()
                small_blocks.append(block)
            large_block.assign_small_blocks(small_blocks)
            self._host_kv_blocks.append(large_block)

        for i in range(self.num_total_host_i_large_blocks):
            large_block = CaptureLargeBlock(
                CacheLevel.HOST_I_CACHE, i, large_block_size, self.num_sb_per_lb
            )
            small_blocks: list[CaptureBlock] = []
            for j in range(self.num_sb_per_lb):
                block: CaptureBlock = self.host_i_block_allocator.allocate_once()
                small_blocks.append(block)
            large_block.assign_small_blocks(small_blocks)
            self._host_i_blocks.append(large_block)

        # Manage num_free_large_blocks directly.
        self.num_free_large_blocks = (
            self.num_total_host_kv_large_blocks + self.num_total_host_i_large_blocks
        )

        # Large block allocator has no watermark.
        self.num_total_blocks = (
            self.gpu_kv_block_allocator.get_num_total_blocks()
            + self.gpu_i_block_allocator.get_num_total_blocks()
            + (self.num_free_large_blocks * self.num_sb_per_lb)
        )

        ctrl = KVControl()
        logger.info(
            f"{Colors.GREEN}[CaptureUnifiedBigLittleBlockAllocator]{Colors.RESET}"
        )
        ctrl.info(f"Large block size: {self.large_block_size}")
        ctrl.info(f"Small block size: {self.block_size}")
        ctrl.info(f"Total blocks: {self.num_total_blocks:,}")
        ctrl.info(
            f"Free small GPU blocks: {self.gpu_kv_block_allocator.get_num_total_blocks() + self.gpu_i_block_allocator.get_num_total_blocks()}"
        )
        ctrl.info(f"Free large HOST blocks: {self.num_free_large_blocks}")
        ctrl.info(f"Free blocks: {self.num_total_blocks:,}")

    def get_num_free_blocks(self):
        num_free_blocks = self.gpu_kv_block_allocator.get_num_free_blocks()
        num_free_blocks += self.gpu_i_block_allocator.get_num_free_blocks()
        num_free_blocks += self.num_free_large_blocks * self.num_sb_per_lb
        return num_free_blocks

    def can_allocate(self, seq_group: SequenceGroup) -> AllocStatus:
        seq = seq_group.get_seq()

        num_required_blocks = BlockTable.get_num_required_blocks(
            seq.get_token_ids(), block_size=self.block_size
        )

        num_free_blocks = self.get_num_free_blocks()
        if num_free_blocks - num_required_blocks < 0:
            return AllocStatus.NEVER
        if self.num_total_blocks - num_required_blocks < 0:
            return AllocStatus.LATER

        return AllocStatus.OK

    def allocate(self, seq: Sequence) -> CaptureBigLittleBlockTable:
        # 1. gpu kv, i are same as before.
        # 2. host kv, i are allocated directly from _host_(kv, i)_blocks.
        token_ids = seq.get_token_ids()
        positions = seq.get_positions()
        seq_len = len(token_ids)

        curr_block_offset = 0
        # ex: curr_block_size = min(16, 35 - 32) = 3
        curr_block_size = min(self.block_size, seq_len - curr_block_offset)
        _allocators = [
            self.gpu_kv_block_allocator,
            self.gpu_i_block_allocator,
        ]
        _curr_allocator = 0
        block_table = CaptureBlockTable()
        big_little_block_table = CaptureBigLittleBlockTable(_block_table=block_table)

        # 1. Allocate GPU KV, I
        while curr_block_size > 0:
            while (
                block := _allocators[_curr_allocator].allocate_once(
                    token_ids[curr_block_offset : curr_block_offset + curr_block_size],
                    positions[curr_block_offset : curr_block_offset + curr_block_size],
                )  # CaptureBlock
            ) is not None:
                big_little_block_table.append_small_block(block)
                curr_block_offset += self.block_size
                curr_block_size = min(self.block_size, seq_len - curr_block_offset)
                if curr_block_size <= 0:
                    break

            if curr_block_size <= 0:
                break

            _curr_allocator += 1
            if _curr_allocator >= len(_allocators):
                # If we pass here, now move to host large block.
                break

        # 2. Allocate HOST KV, I
        _curr_allocator = 0
        large_block: CaptureLargeBlock = None
        while curr_block_size > 0:
            if large_block is None:
                if _curr_allocator == 0 and len(self._host_kv_blocks) > 0:
                    large_block: CaptureLargeBlock = self._host_kv_blocks.pop(0)

                    # When host_kv_block runs out, allocator++.
                    if len(self._host_kv_blocks) == 0:
                        _curr_allocator += 1
                else:
                    assert len(self._host_i_blocks) > 0
                    large_block: CaptureLargeBlock = self._host_i_blocks.pop(0)
                    self.num_free_large_blocks -= 1

            block: CaptureBlock = large_block.allocate_small_block(
                token_ids[curr_block_offset : curr_block_offset + curr_block_size],
                positions[curr_block_offset : curr_block_offset + curr_block_size],
            )
            curr_block_offset += self.block_size
            curr_block_size = min(self.block_size, seq_len - curr_block_offset)

            if not large_block.has_free_small_block() or curr_block_size <= 0:
                # Add to _block_table inside append_large_block.
                big_little_block_table.append_large_block(large_block)
                large_block = None

        return big_little_block_table

    def can_append_slots(self, bl_block_table: CaptureBigLittleBlockTable) -> bool:
        # 1. gpu kv, i are same as before.
        # 2. For host kv, i, check if there are large blocks, and if there are no large blocks,
        # check if there are small blocks in the large blocks we have.
        if (
            self.gpu_kv_block_allocator.has_free_block()
            or self.gpu_i_block_allocator.has_free_block()
        ):
            return True

        if len(self._host_kv_blocks) > 0 or len(self._host_i_blocks) > 0:
            return True

        return bl_block_table.can_append_slots()

    def append_slots(self, seq: Sequence, bl_block_table: CaptureBigLittleBlockTable):
        if len(seq.get_token_ids()) == bl_block_table._num_tokens:
            # If these are equal, all tokens are already stored in block_table.
            # This applies in the decode right after prefill ends.
            return

        new_token = seq.get_token_ids()[-1]
        new_pos = seq.get_positions()[-1]
        allocator = None
        next_large_block = None
        large_block_from = None  # 0: kv, 1: i

        if self.gpu_kv_block_allocator.has_free_block():
            allocator = self.gpu_kv_block_allocator
            next_large_block = None

        elif self.gpu_i_block_allocator.has_free_block():
            allocator = self.gpu_i_block_allocator
            next_large_block = None

        elif len(self._host_kv_blocks) > 0:
            allocator = None
            next_large_block = self._host_kv_blocks[0]
            large_block_from = 0

        elif len(self._host_i_blocks) > 0:
            allocator = None
            next_large_block = self._host_i_blocks[0]
            large_block_from = 1

        append_token_result: CaptureBigLittleTableAppendTokenResult = (
            bl_block_table.append_token(allocator, next_large_block, new_token, new_pos)
        )

        if append_token_result == CaptureBigLittleTableAppendTokenResult.SMALL_ALLOC:
            pass

        elif append_token_result == CaptureBigLittleTableAppendTokenResult.LARGE_ALLOC:
            if large_block_from == 0:
                self._host_kv_blocks.pop(0)
            elif large_block_from == 1:
                self._host_i_blocks.pop(0)
            self.num_free_large_blocks -= 1

    def free(self, bl_block_table: CaptureBigLittleBlockTable):
        for block in bl_block_table._blocks:
            if isinstance(block, CaptureBlock):
                block: CaptureBlock
                if block.cache_level == CacheLevel.GPU_KV_CACHE:
                    self.gpu_kv_block_allocator.free(block)
                elif block.cache_level == CacheLevel.GPU_I_CACHE:
                    self.gpu_i_block_allocator.free(block)
            else:
                block: CaptureLargeBlock
                block.free()
                self.num_free_large_blocks += 1
