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

from typing import Optional, Iterable, TYPE_CHECKING
from dataclasses import dataclass, field

from vllm.capture_constant import *
from vllm.core.block.interfaces import Block, BlockAllocator, Device
from vllm.core.block.block_table import BlockTable
from vllm.core.interfaces import AllocStatus
from vllm.sequence import Sequence, SequenceGroup, SequenceStatus
from vllm.utils import CacheLevel, cdiv
from vllm.kvcontrol import *
from vllm.logger import *


class CaptureBlock(Block):
    def __init__(
        self,
        token_ids: list[int] = [],
        positions: list[int] = [],
        block_size: int = None,
        block_id: Optional[int] = None,
        device: Device = None,
        cache_level: CacheLevel = None,
    ):
        self._token_ids: list[int] = token_ids
        self._positions: list[int] = positions
        self._block_size = block_size
        self._block_id = block_id  # physical block number
        self._device = device
        self._cache_level = cache_level

    def append_token_ids(
        self, token_ids: list[int], positions: list[int] = None
    ) -> None:
        assert self.num_empty_slots >= len(token_ids)
        self._token_ids.extend(token_ids)
        if positions is not None:
            self._positions.extend(positions)

    def free(self):
        self._token_ids.clear()
        self._positions.clear()

    @property
    def block_id(self) -> Optional[int]:
        return self._block_id

    @block_id.setter
    def block_id(self, value: Optional[int]) -> None:
        self._block_id = value

    @property
    def is_full(self) -> bool:
        return self.num_empty_slots == 0

    @property
    def is_empty(self) -> bool:
        return self.num_empty_slots == self._block_size

    @property
    def num_empty_slots(self) -> int:
        return self._block_size - len(self._token_ids)

    @property
    def num_used_slots(self) -> int:
        return len(self._token_ids)

    @property
    def token_ids(self) -> list[int]:
        return self._token_ids

    @token_ids.setter
    def token_ids(self, value: list[int]) -> None:
        self._token_ids = value

    @property
    def positions(self) -> list[int]:
        return self._positions

    @positions.setter
    def positions(self, value: list[int]) -> None:
        self._positions = value

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def device(self) -> Device:
        return self._device

    @property
    def cache_level(self) -> CacheLevel:
        return self._cache_level

    @property
    def is_act_block(self) -> bool:
        return self._cache_level in [
            CacheLevel.GPU_I_CACHE,
            CacheLevel.HOST_I_CACHE,
            CacheLevel.HOST_DA_I_CACHE,
        ]

    @property
    def is_kv_block(self) -> bool:
        return self._cache_level in [
            CacheLevel.GPU_KV_CACHE,
            CacheLevel.HOST_KV_CACHE,
            CacheLevel.HOST_DA_KV_CACHE,
        ]

    @property
    def is_da_block(self) -> bool:
        # Direct-accessible block that doesn't go through buffer
        return self._cache_level in [
            CacheLevel.GPU_KV_CACHE,
            CacheLevel.HOST_DA_KV_CACHE,
            CacheLevel.HOST_DA_I_CACHE,
        ]

    @property
    def is_indirect_block(self) -> bool:
        return self._cache_level in [
            CacheLevel.GPU_I_CACHE,
            CacheLevel.HOST_I_CACHE,
            CacheLevel.HOST_KV_CACHE,
        ]

    @property
    def is_host_kv_block(self) -> bool:
        return self._cache_level == CacheLevel.HOST_KV_CACHE

    @property
    def is_host_act_block(self) -> bool:
        return self._cache_level == CacheLevel.HOST_I_CACHE

    @property
    def is_gpu_block(self) -> bool:
        return self._device == Device.GPU

    @property
    def is_host_block(self) -> bool:
        return self._device == Device.CPU

    def __repr__(self):
        return f"CaptureBlock(block_id={self._block_id}, block_size={self._block_size}, device={self._device}, cache_level={self._cache_level})"

    ## The following are not implemented
    @property
    def prev_block(self) -> Optional["Block"]:
        raise NotImplementedError

    @property
    def content_hash(self) -> Optional[int]:
        return None

    @property
    def computed(self) -> bool:
        raise NotImplementedError

    @computed.setter
    def computed(self, value) -> None:
        raise NotImplementedError

    @property
    def last_accessed(self) -> float:
        raise NotImplementedError

    @last_accessed.setter
    def last_accessed(self, last_accessed_ts: float):
        raise NotImplementedError


@dataclass
class CaptureAllocStatus:
    alloc_status: AllocStatus
    num_allocated_gpu_kv_blocks: int = 0
    num_allocated_gpu_i_blocks: int = 0
    num_allocated_host_kv_blocks: int = 0
    num_allocated_host_i_blocks: int = 0


@dataclass
class CaptureBlockTable:
    # CaptureBlockTable is used directly by other modules to get block list,
    # so large blocks should be managed in a separate block table.
    _block_size: int = 0
    _blocks: list[CaptureBlock] = field(default_factory=list)
    _act_cache_positions: list[int] = field(
        default_factory=list
    )  # positions for icache
    _num_tokens: int = 0
    _num_indirect_act_tokens: int = 0
    _num_indirect_kv_tokens: int = 0
    _has_act_block: bool = False
    _has_indirect_block: bool = False

    def append_block(self, block: CaptureBlock):
        # Fill block with token_ids before calling append_block.
        if self._block_size == 0:
            self._block_size = block.block_size
        self._blocks.append(block)
        num_tokens = len(block.token_ids)
        self._num_tokens += num_tokens
        if block.is_indirect_block:
            self._has_indirect_block = True
            if block.is_act_block:
                self._has_act_block = True
                self._act_cache_positions.extend(block.positions)
                self._num_indirect_act_tokens += num_tokens
            else:
                self._num_indirect_kv_tokens += num_tokens

    def append_token(self, allocator: "CaptureBlockAllocator", token_id: int, pos: int):
        # WARNING: A block is needed to store KV created in this iteration.
        # If position (_num_tokens + 1) doesn't exist, allocate a new block.
        # For example, when appending 31st token, the 32nd token will be
        # created in this iteration, so a block to store 32nd token is needed.
        # (append_token is executed after token is generated in iteration)
        this_iter_token_block_idx = (self._num_tokens + 1) // self._block_size
        block_idx = self._num_tokens // self._block_size

        if block_idx >= len(self._blocks):
            block = allocator.allocate_once([], [])
            self.append_block(block)

        self._blocks[block_idx].append_token_ids([token_id], [pos])
        self._num_tokens += 1
        if self._blocks[block_idx].is_indirect_block:
            self._has_indirect_block = True
            if self._blocks[block_idx].is_act_block:
                self._act_cache_positions.append(pos)
                self._has_act_block = True
                self._num_indirect_act_tokens += 1
            else:
                self._num_indirect_kv_tokens += 1

    @property
    def blocks(self) -> list[CaptureBlock]:
        return self._blocks

    @property
    def act_cache_positions(self) -> list[int]:
        return self._act_cache_positions

    @property
    def num_tokens(self):
        return self._num_tokens

    @property
    def num_indirect_tokens(self) -> int:
        return self._num_indirect_act_tokens + self._num_indirect_kv_tokens

    @property
    def num_indirect_act_tokens(self) -> int:
        return self._num_indirect_act_tokens

    @property
    def num_indirect_kv_tokens(self) -> int:
        return self._num_indirect_kv_tokens

    @property
    def is_allocated(self):
        return self._num_tokens > 0

    @property
    def has_act_block(self) -> bool:
        return self._has_act_block

    @property
    def has_indirect_block(self) -> bool:
        return self._has_indirect_block


class CaptureBlockAllocator(BlockAllocator):
    """A simple block allocator that manages blocks of memory without prefix
    caching.

    Args:
        create_block (Block.Factory): A factory function for creating new
            blocks. This is used when a NaiveBlockAllocator is composed within
            a prefix caching allocator -- the naive block allocator must
            construct prefix caching blocks (but shouldn't know anything else
            about them).
        num_blocks (int): The total number of blocks to manage.
        block_size (int): The size of each block in tokens.
        block_ids (Optional[Iterable[int]], optional): An optional iterable of
            block IDs. If not provided, block IDs will be assigned sequentially
            from 0 to num_blocks - 1.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        cache_level: CacheLevel,
        block_ids: Optional[Iterable[int]] = None,
    ):
        # CaptureBlockAllocator doesn't support cow and reference counting.
        if block_ids is None:
            block_ids = range(num_blocks)

        self._free_block_indices: set[int] = set(block_ids)
        self._all_block_indices = frozenset(block_ids)
        assert len(self._all_block_indices) == num_blocks

        self._block_size = block_size
        self._cache_level = cache_level
        if cache_level in [CacheLevel.GPU_KV_CACHE, CacheLevel.GPU_I_CACHE]:
            self._device = Device.GPU
        else:
            self._device = Device.CPU

    def allocate_once(
        self, token_ids: list[int] = [], positions: list[int] = []
    ) -> Optional[Block]:
        # Return None if block allocation fails.

        assert len(token_ids) <= self._block_size
        if (block_id := self._allocate_new_block_id()) is None:
            return None

        return CaptureBlock(
            block_id=block_id,
            block_size=self._block_size,
            token_ids=token_ids,
            positions=positions,
            cache_level=self._cache_level,
            device=self._device,
        )

    def free(self, block: Block) -> None:
        assert block.block_id is not None
        self._free_block_id(block.block_id)

        # Mark the block as having no allocation.
        block.block_id = None

    def get_num_free_blocks(self) -> int:
        return len(self._free_block_indices)

    def get_num_total_blocks(self) -> int:
        return len(self._all_block_indices)

    def get_num_allocated_blocks(self) -> int:
        return self.get_num_total_blocks() - self.get_num_free_blocks()

    def _allocate_new_block_id(self) -> Optional[int]:
        if not self._free_block_indices:
            return None

        block_id = next(iter(self._free_block_indices))
        self._free_block_indices.remove(block_id)
        return block_id

    def _free_block_id(self, block_id: int) -> None:
        self._free_block_indices.add(block_id)

    def has_free_block(self) -> bool:
        return len(self._free_block_indices) != 0

    @property
    def all_block_ids(self) -> frozenset[int]:
        return self._all_block_indices

    ## The following are not implemented

    def allocate_immutable(
        self,
        prev_block: Optional[Block],
        token_ids: list[int],
    ) -> Block:
        """Allocates a new immutable block with the given token IDs, linked to
        the previous block.

        Args:
            prev_block (Optional[Block]): The previous block in the sequence. If
                None, then the block to be allocated is the first block in the
                sequence.
            token_ids (list[int]): The token IDs to be stored in the new block.

        Returns:
            Block: The newly allocated immutable block.
        """
        # Immutable block if token_ids don't fill block_size.
        # Not used.
        # block: CaptureBlock = self.allocate_mutable(prev_block=None)
        # block.append_token_ids(token_ids)
        # return block
        raise NotImplementedError

    def allocate_mutable(self, prev_block: Optional[Block]) -> Block:
        """Allocates a new mutable block, linked to the previous block.

        Args:
            prev_block (Optional[Block]): The previous block in the sequence. If
                None, then the block to be allocated is the first block in the
                sequence.

        Returns:
            Block: The newly allocated mutable block.
        """
        # Mutable block if token_ids don't completely fill block_size.
        # Not used.
        # block_id = self._allocate_new_block_id()
        # return CaptureBlock(
        #     block_id=block_id,
        #     block_size=self._block_size,
        #     token_ids=[],
        #     positions=[],
        #     cache_level=self._cache_level,
        #     device=self._device,
        # )
        raise NotImplementedError

    @property
    def refcounter(self):
        raise NotImplementedError

    def fork(self, last_block: Block) -> list[Block]:
        raise NotImplementedError

    def cow_block_if_not_appendable(self, block: Block) -> Optional[int]:
        """Performs a copy-on-write operation on the given block if it is not
        appendable.

        Args:
            block (Block): The block to check for copy-on-write.

        Returns:
            Optional[int]: The block index of the new block if a copy-on
                -write operation was performed, or the original block index if
                no copy-on-write was necessary.
        """
        raise NotImplementedError

    def clear_copy_on_writes(self) -> list[tuple[int, int]]:
        """Returns the copy-on-write source->destination mapping and clears it.

        Returns:
            List[Tuple[int, int]]: A list mapping source
                block indices to destination block indices.
        """
        raise NotImplementedError

    def mark_blocks_as_accessed(self, block_ids: list[int], now: float) -> None:
        """Mark blocks as accessed, used in prefix caching.

        Since the naive allocator does not implement prefix caching, we do
        nothing.
        """
        raise NotImplementedError

    def mark_blocks_as_computed(self, block_ids: list[int]) -> None:
        """Mark blocks as computed, used in prefix caching.

        Since the naive allocator does not implement prefix caching, we do
        nothing.
        """
        raise NotImplementedError

    def get_common_computed_block_ids(
        self, seq_block_ids: list[list[int]]
    ) -> list[int]:
        """Determine blocks that can be skipped in prefill.

        Since the naive allocator does not support prefix caching, always return
        an empty list.
        """
        raise NotImplementedError

    def promote_to_immutable_block(self, block: Block) -> int:
        raise NotImplementedError


class CaptureUnifiedBlockAllocator:
    def __init__(
        self,
        block_size,
        num_gpu_kv_blocks: int,
        num_gpu_i_blocks: int,
        num_host_kv_blocks: int,
        num_host_i_blocks: int,
        watermark: float,
    ):
        self.block_size = block_size
        self.watermark = watermark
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

        self._last_allocated_allocator_idx = 0  # for round-robin

        self.num_total_blocks = (
            self.gpu_kv_block_allocator.get_num_total_blocks()
            + self.gpu_i_block_allocator.get_num_total_blocks()
            + self.host_kv_block_allocator.get_num_total_blocks()
            + self.host_i_block_allocator.get_num_total_blocks()
        )
        self.num_watermark_blocks = int(self.num_total_blocks * self.watermark)

        self.num_over_alloc_act_blocks = (
            0  # Number of act blocks allocated beyond the target
        )

        ctrl = KVControl()
        logger.info(f"{Colors.GREEN}[CaptureUnifiedBlockAllocator]{Colors.RESET}")
        ctrl.info(f"Total blocks: {self.num_total_blocks:,}")
        ctrl.info(f"Watermark blocks: {self.num_watermark_blocks:,}")
        ctrl.info(f"Free blocks: {self.num_total_blocks - self.num_watermark_blocks:,}")

    def get_num_free_blocks(self):
        num_free_blocks = self.gpu_kv_block_allocator.get_num_free_blocks()
        num_free_blocks += self.gpu_i_block_allocator.get_num_free_blocks()
        num_free_blocks += self.host_kv_block_allocator.get_num_free_blocks()
        num_free_blocks += self.host_i_block_allocator.get_num_free_blocks()
        return num_free_blocks

    def get_num_gpu_free_blocks(self):
        num_free_blocks = self.gpu_kv_block_allocator.get_num_free_blocks()
        num_free_blocks += self.gpu_i_block_allocator.get_num_free_blocks()
        return num_free_blocks

    def get_num_host_free_blocks(self):
        num_free_blocks = self.host_kv_block_allocator.get_num_free_blocks()
        num_free_blocks += self.host_i_block_allocator.get_num_free_blocks()
        return num_free_blocks

    def can_allocate(self, seq_group: SequenceGroup) -> AllocStatus:
        seq = seq_group.get_seq()

        num_required_blocks = BlockTable.get_num_required_blocks(
            seq.get_token_ids(), block_size=self.block_size
        )

        num_free_blocks = self.get_num_free_blocks()
        if self.num_total_blocks - num_required_blocks < self.num_watermark_blocks:
            return AllocStatus.NEVER
        if num_free_blocks - num_required_blocks < self.num_watermark_blocks:
            return AllocStatus.LATER

        return AllocStatus.OK

    def allocate(self, seq: Sequence) -> CaptureBlockTable:
        token_ids = seq.get_token_ids()
        positions = seq.get_positions()
        seq_len = len(token_ids)

        curr_block_offset = 0
        curr_block_size = min(self.block_size, seq_len - curr_block_offset)
        _allocators = [
            self.gpu_i_block_allocator,
            self.gpu_kv_block_allocator,
            self.host_i_block_allocator,
            self.host_kv_block_allocator,
        ]
        _curr_allocator = 0
        block_table = CaptureBlockTable()

        while curr_block_size > 0:
            while (
                block := _allocators[_curr_allocator].allocate_once(
                    token_ids[curr_block_offset : curr_block_offset + curr_block_size],
                    positions[curr_block_offset : curr_block_offset + curr_block_size],
                )  # CaptureBlock
            ) is not None:
                block_table.append_block(block)
                curr_block_offset += self.block_size
                curr_block_size = min(self.block_size, seq_len - curr_block_offset)
                if curr_block_size <= 0:
                    break

            if curr_block_size <= 0:
                break

            _curr_allocator += 1
            if _curr_allocator >= len(_allocators):
                # Should have been filtered by can_allocate before reaching here.
                raise RuntimeError("No free blocks available")

        return block_table

    def allocate_by_round_robin(self, seq: Sequence) -> CaptureBlockTable:
        token_ids = seq.get_token_ids()
        positions = seq.get_positions()
        seq_len = len(token_ids)

        curr_block_offset = 0
        curr_block_size = min(self.block_size, seq_len - curr_block_offset)
        _allocators = [
            self.gpu_i_block_allocator,
            self.host_i_block_allocator,
            self.host_kv_block_allocator,
        ]
        _curr_allocator = 0
        _skip_allocators: list[int] = []
        block_table = CaptureBlockTable()

        while curr_block_size > 0:
            while (
                block := _allocators[_curr_allocator].allocate_once(
                    token_ids[curr_block_offset : curr_block_offset + curr_block_size],
                    positions[curr_block_offset : curr_block_offset + curr_block_size],
                )  # CaptureBlock
            ) is not None:
                block_table.append_block(block)
                curr_block_offset += self.block_size
                curr_block_size = min(self.block_size, seq_len - curr_block_offset)
                if curr_block_size <= 0:
                    break
                _curr_allocator = (_curr_allocator + 1) % len(_allocators)
                while _curr_allocator in _skip_allocators:
                    _curr_allocator = (_curr_allocator + 1) % len(_allocators)

            if curr_block_size <= 0:
                break

            _skip_allocators.append(_curr_allocator)
            _curr_allocator = (_curr_allocator + 1) % len(_allocators)
            while _curr_allocator in _skip_allocators:
                _curr_allocator = (_curr_allocator + 1) % len(_allocators)

            if _curr_allocator >= len(_allocators):
                # Should have been filtered by can_allocate before reaching here.
                raise RuntimeError("No free blocks available")

        self._last_allocated_allocator_idx = _curr_allocator
        return block_table

    def allocate_by_balance(self, seq: Sequence) -> CaptureBlockTable:
        const = CaptureConstant()
        # return self.allocate_by_balance_has_budget(seq)
        return self.allocate_by_balance_has_not_budget(seq)

        if const.cond_has_recomp_budget:
            return self.allocate_by_balance_has_budget(seq)
        else:
            return self.allocate_by_balance_has_not_budget(seq)

    def allocate_by_balance_has_not_budget(self, seq: Sequence) -> CaptureBlockTable:
        # If T_recomp < 0, allocate proportionally from the start.
        # Since recomp takes long, actively allocate KV to host memory.
        const = CaptureConstant()
        token_ids = seq.get_token_ids()
        positions = seq.get_positions()
        seq_len = len(token_ids)
        ratio_act_cache: float = const.ratio_act_cache
        num_required_blocks = cdiv(seq_len, const.block_size)
        num_required_act_blocks = int(num_required_blocks * ratio_act_cache)
        num_required_kv_blocks = num_required_blocks - num_required_act_blocks
        num_allocated_act_blocks = 0
        num_allocated_kv_blocks = 0

        # Try to allocate according to required blocks, but if insufficient,
        # allocate remaining blocks.

        curr_block_offset = 0
        curr_block_size = min(self.block_size, seq_len - curr_block_offset)
        _allocators: list[CaptureBlockAllocator] = [
            self.gpu_i_block_allocator,  # 0
            self.host_i_block_allocator,  # 1
            self.host_kv_block_allocator,  # 2
        ]
        _curr_allocator = 0
        flag_no_check_act_limit = (
            False  # If True, need to fill act because kv is insufficient.
        )
        block_table = CaptureBlockTable()

        ## eurosys 25
        while curr_block_size > 0:
            while (
                block := _allocators[_curr_allocator].allocate_once(
                    token_ids[curr_block_offset : curr_block_offset + curr_block_size],
                    positions[curr_block_offset : curr_block_offset + curr_block_size],
                )  # CaptureBlock
            ) is not None:
                block_table.append_block(block)
                curr_block_offset += self.block_size
                curr_block_size = min(self.block_size, seq_len - curr_block_offset)

                if _curr_allocator < 2:
                    num_allocated_act_blocks += 1
                else:
                    num_allocated_kv_blocks += 1

                # If all act blocks are allocated, allocate kv blocks.
                if not flag_no_check_act_limit and (
                    num_allocated_act_blocks >= num_required_act_blocks
                ):
                    _curr_allocator = 2

                if curr_block_size <= 0:
                    break

            if curr_block_size <= 0:
                break

            _curr_allocator += 1
            if _curr_allocator >= len(_allocators):
                if num_allocated_act_blocks >= num_required_act_blocks:
                    # Moved to kv after filling act quota, but kv is insufficient
                    _curr_allocator = 0
                    flag_no_check_act_limit = True
                else:
                    # Couldn't even fill act quota?
                    # Should have been filtered by can_allocate before reaching here.
                    raise RuntimeError("No free blocks available")

        return block_table

    def allocate_by_balance_has_budget(self, seq: Sequence) -> CaptureBlockTable:
        const = CaptureConstant()
        token_ids = seq.get_token_ids()
        positions = seq.get_positions()
        seq_len = len(token_ids)
        num_required_blocks = cdiv(seq_len, const.block_size)

        ##### ON HOLD #####
        num_next_recomp_gpu_blocks = min(
            self.gpu_i_block_allocator.get_num_total_blocks(),
            self.gpu_i_block_allocator.get_num_allocated_blocks() + num_required_blocks,
        )
        model_name = const.capture_config.model_name
        T_recomp_gpu = 1.2 * T_recompute_ms(model_name, num_next_recomp_gpu_blocks)

        if const.gpu_wgt_ratio is not None:
            host_wgt_ratio: float = 1 - const.gpu_wgt_ratio
        else:
            host_wgt_ratio = 1
        T_load_wgt = T_load_wgt_ms(model_name, host_wgt_ratio)

        T_remain_budget: float = T_load_wgt - T_recomp_gpu
        cond_has_budget = T_remain_budget > 0
        ##### ON HOLD #####

        ## eurosys 25
        # ratio_act_cache: float = const.ratio_act_cache
        # num_required_act_blocks = int(num_required_blocks * ratio_act_cache)
        # num_required_kv_blocks = num_required_blocks - num_required_act_blocks
        # num_allocated_act_blocks = 0
        # num_allocated_kv_blocks = 0

        ## icml 25
        ratio_act_cache: float = const.ratio_act_cache
        ratio_act_remain: float = const.ratio_act_cache_remain
        num_target_act_remain_blocks: Optional[int] = (
            None  # If not None, means allocating proportionally beyond ACT_init.
        )
        num_alloc_act_remain_blocks: int = (
            None  # If alloc <= target, allocate act; if alloc > target, allocate kv
        )

        # Try to allocate according to required blocks, but if insufficient,
        # allocate remaining blocks.

        curr_block_offset = 0
        curr_block_size = min(self.block_size, seq_len - curr_block_offset)
        _allocators: list[CaptureBlockAllocator] = [
            self.gpu_i_block_allocator,  # 0
            self.host_i_block_allocator,  # 1
            self.host_kv_block_allocator,  # 2
        ]
        _curr_allocator = None
        block_table = CaptureBlockTable()

        # ACT_alloc = number of blocks allocated by host_i_block_allocator
        # If ACT_alloc > ACT_init, allocate ACT_remain and KV_remain in ratio ACT_remain : KV_remain
        # If ACT_alloc <= ACT_init, allocate host_act first
        # If host_act is empty but host_kv exists, allocate host_kv first
        # If host_kv is empty but host_act exists, allocate host_act first

        while curr_block_size > 0:
            # 1. If GPU has space, allocate to GPU first
            if self.gpu_i_block_allocator.has_free_block():
                _curr_allocator = self.gpu_i_block_allocator

            # 2. If host_act exists but host_kv doesn't, always allocate to host_act
            elif self.host_i_block_allocator.has_free_block() and (
                not self.host_kv_block_allocator.has_free_block()
            ):
                _curr_allocator = self.host_i_block_allocator

            # 3. If host_kv exists but host_act doesn't, allocate to host_kv
            elif self.host_kv_block_allocator.has_free_block() and (
                not self.host_i_block_allocator.has_free_block()
            ):
                _curr_allocator = self.host_kv_block_allocator

            # 4. If moved to proportional allocation phase in step 5, allocate proportionally
            elif (num_target_act_remain_blocks is not None) and (
                num_alloc_act_remain_blocks is not None
            ):
                if num_alloc_act_remain_blocks < num_target_act_remain_blocks:
                    _curr_allocator = self.host_i_block_allocator
                    num_alloc_act_remain_blocks += 1
                else:
                    _curr_allocator = self.host_kv_block_allocator

            # 5. If both have free blocks, check ACT_init
            elif (
                self.host_i_block_allocator.has_free_block()
                and self.host_kv_block_allocator.has_free_block()
            ):
                # WARNING: (ACT, KV)_init, (ACT, KV)_remain are all host blocks.
                num_alloc_host_act_blocks = (
                    self.host_i_block_allocator.get_num_allocated_blocks()
                )

                # If ACT_init > ACT_alloc, allocate host_act first
                if num_alloc_host_act_blocks >= const.num_host_act_init_blocks:
                    _curr_allocator = self.host_i_block_allocator

                # If ACT_init <= ACT_alloc, allocate in ratio ACT_remain : KV_remain
                else:
                    # num_target_act_remain_blocks = int(
                    #     num_required_blocks * ratio_act_remain
                    # )
                    num_target_act_remain_blocks = int(
                        num_required_blocks * ratio_act_cache
                    )
                    if num_target_act_remain_blocks == 0:
                        num_alloc_act_remain_blocks = 0
                        _curr_allocator = self.host_kv_block_allocator
                    else:
                        num_alloc_act_remain_blocks = 1
                        _curr_allocator = self.host_i_block_allocator
            else:
                # Should not reach here.
                raise RuntimeError("No free blocks available")

            block = _curr_allocator.allocate_once(
                token_ids[curr_block_offset : curr_block_offset + curr_block_size],
                positions[curr_block_offset : curr_block_offset + curr_block_size],
            )
            assert block is not None
            block_table.append_block(block)
            curr_block_offset += self.block_size
            curr_block_size = min(self.block_size, seq_len - curr_block_offset)

        return block_table

    def get_free_allocator(self):
        if self.gpu_i_block_allocator.has_free_block():
            return self.gpu_i_block_allocator
        if self.gpu_kv_block_allocator.has_free_block():
            return self.gpu_kv_block_allocator
        if self.host_i_block_allocator.has_free_block():
            return self.host_i_block_allocator
        if self.host_kv_block_allocator.has_free_block():
            return self.host_kv_block_allocator
        return None

    def can_append_slots(self):
        # Capture doesn't support beam search.
        # Check if allocator can allocate more (not block_table)
        return (
            self.gpu_kv_block_allocator.has_free_block()
            or self.gpu_i_block_allocator.has_free_block()
            or self.host_kv_block_allocator.has_free_block()
            or self.host_i_block_allocator.has_free_block()
        )

    def append_slots(self, seq: Sequence, block_table: CaptureBlockTable):
        # Always append the last token.
        if len(seq.get_token_ids()) == block_table.num_tokens:
            # If equal, all tokens are already stored in block_table.
            # This case applies to decode right after prefill ends.
            # TODO: Consider whether to allocate one more at that time.
            return

        new_token = seq.get_token_ids()[-1]
        new_pos = seq.get_positions()[-1]
        block_table.append_token(self.get_free_allocator(), new_token, new_pos)

    def append_slots_by_round_robin(
        self, seq: Sequence, block_table: CaptureBlockTable
    ):
        if len(seq.get_token_ids()) == block_table.num_tokens:
            return

        new_token = seq.get_token_ids()[-1]
        new_pos = seq.get_positions()[-1]

        _allocators = [
            self.gpu_i_block_allocator,
            self.host_i_block_allocator,
            self.host_kv_block_allocator,
        ]
        _curr_allocator = (self._last_allocated_allocator_idx + 1) % len(_allocators)
        while not _allocators[_curr_allocator].has_free_block():
            _curr_allocator = (_curr_allocator + 1) % len(_allocators)

        block_table.append_token(_allocators[_curr_allocator], new_token, new_pos)
        self._last_allocated_allocator_idx = _curr_allocator

    def append_slots_by_balance(self, seq: Sequence, block_table: CaptureBlockTable):
        # Always append the last token.
        if len(seq.get_token_ids()) == block_table.num_tokens:
            # If equal, all tokens are already stored in block_table.
            # This case applies to decode right after prefill ends.
            # TODO: Consider whether to allocate one more at that time.
            return

        new_token = seq.get_token_ids()[-1]
        new_pos = seq.get_positions()[-1]
        const = CaptureConstant()

        num_alloc_act_blocks = cdiv(
            block_table.num_indirect_act_tokens, const.block_size
        )
        num_alloc_kv_blocks = cdiv(block_table.num_indirect_kv_tokens, const.block_size)
        ratio_alloc_act_blocks: float = num_alloc_act_blocks / float(
            num_alloc_act_blocks + num_alloc_kv_blocks
        )
        ratio_act_cache: float = const.ratio_act_cache

        allocator: CaptureBlockAllocator = None
        if ratio_alloc_act_blocks < ratio_act_cache:
            ## ics 25
            # if self.gpu_i_block_allocator.has_free_block():
            #     allocator = self.gpu_i_block_allocator
            # elif (
            #     self.num_over_alloc_act_blocks > 0
            #     and self.host_kv_block_allocator.has_free_block()
            # ):
            #     allocator = self.host_kv_block_allocator
            # elif self.host_i_block_allocator.has_free_block():
            #     allocator = self.host_i_block_allocator
            # else:
            #     allocator = self.host_kv_block_allocator

            # eurosys 25
            if self.gpu_i_block_allocator.has_free_block():
                allocator = self.gpu_i_block_allocator
            elif self.host_i_block_allocator.has_free_block():
                allocator = self.host_i_block_allocator
            else:
                allocator = self.host_kv_block_allocator
        else:
            ## eurosys 25
            if self.host_kv_block_allocator.has_free_block():
                allocator = self.host_kv_block_allocator
            elif self.gpu_i_block_allocator.has_free_block():
                allocator = self.gpu_i_block_allocator
            else:
                allocator = self.host_i_block_allocator

            ## ics 25
            # if self.gpu_i_block_allocator.has_free_block():
            #     allocator = self.gpu_i_block_allocator
            # elif self.host_kv_block_allocator.has_free_block():
            #     allocator = self.host_kv_block_allocator
            # elif self.gpu_kv_block_allocator.has_free_block():
            #     allocator = self.gpu_kv_block_allocator
            # else:
            #     allocator = self.host_i_block_allocator

        block_table.append_token(allocator, new_token, new_pos)

    # def append_slots_by_balance(self, seq: Sequence, block_table: CaptureBlockTable):
    #     # NOTE: for now, always append the last token.
    #     if len(seq.get_token_ids()) == block_table.num_tokens:
    #         # If they're equal, all tokens are already stored in block_table.
    #         # This applies in the first decode right after prefill ends.
    #         # TODO: need to think about whether to allocate one more even then.
    #         return

    #     new_token = seq.get_token_ids()[-1]
    #     new_pos = seq.get_positions()[-1]
    #     const = CaptureConstant()

    #     num_alloc_act_blocks = cdiv(
    #         block_table.num_indirect_act_tokens, const.block_size
    #     )
    #     num_alloc_kv_blocks = cdiv(block_table.num_indirect_kv_tokens, const.block_size)
    #     ratio_alloc_act_blocks: float = num_alloc_act_blocks / float(
    #         num_alloc_act_blocks + num_alloc_kv_blocks
    #     )
    #     # ratio_act_cache: float = const.ratio_act_cache
    #     ratio_act_remain: float = const.ratio_act_cache_remain

    #     allocator: CaptureBlockAllocator = None
    #     if ratio_alloc_act_blocks < ratio_act_remain:
    #         ## icml 25
    #         if self.gpu_i_block_allocator.has_free_block():
    #             allocator = self.gpu_i_block_allocator
    #         elif self.host_i_block_allocator.has_free_block():
    #             allocator = self.host_i_block_allocator
    #         else:
    #             allocator = self.host_kv_block_allocator

    #         ## eurosys 25
    #         # if self.gpu_i_block_allocator.has_free_block():
    #         #     allocator = self.gpu_i_block_allocator
    #         # elif self.host_i_block_allocator.has_free_block():
    #         #     allocator = self.host_i_block_allocator
    #         # else:
    #         #     allocator = self.host_kv_block_allocator
    #     else:
    #         ## eurosys 25
    #         # if self.host_kv_block_allocator.has_free_block():
    #         #     allocator = self.host_kv_block_allocator
    #         # elif self.gpu_i_block_allocator.has_free_block():
    #         #     allocator = self.gpu_i_block_allocator
    #         # else:
    #         #     allocator = self.host_i_block_allocator

    #         ## icml 25
    #         if self.gpu_i_block_allocator.has_free_block():
    #             allocator = self.gpu_i_block_allocator
    #         elif self.host_kv_block_allocator.has_free_block():
    #             allocator = self.host_kv_block_allocator
    #         elif self.gpu_kv_block_allocator.has_free_block():
    #             allocator = self.gpu_kv_block_allocator
    #         else:
    #             allocator = self.host_i_block_allocator

    #     block_table.append_token(allocator, new_token, new_pos)

    def free(self, block_table: CaptureBlockTable):
        for block in block_table.blocks:
            match block.cache_level:
                case CacheLevel.GPU_KV_CACHE:
                    self.gpu_kv_block_allocator.free(block)
                case CacheLevel.GPU_I_CACHE:
                    self.gpu_i_block_allocator.free(block)
                case CacheLevel.HOST_KV_CACHE:
                    self.host_kv_block_allocator.free(block)
                case CacheLevel.HOST_I_CACHE:
                    self.host_i_block_allocator.free(block)
                case _:
                    raise RuntimeError("Invalid cache level")


if __name__ == "__main__":
    # TEST

    allocator = CaptureBlockAllocator(32, 16, CacheLevel.GPU_KV_CACHE)
    blks: list[CaptureBlock] = []
    for i in range(10):
        block = allocator.allocate_mutable(None)
        print(block)
        blks.append(block)
    for block in blks:
        allocator.free(block)
    print(allocator.get_num_free_blocks())
    print(allocator.get_num_total_blocks())
    for i in range(10):
        print(allocator.allocate_mutable(None))
