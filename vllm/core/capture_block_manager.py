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

from vllm.core.block.capture_block import *
from vllm.core.block.capture_big_little_block import *
from vllm.core.block.block_table import BlockTable
from vllm.core.interfaces import BlockSpaceManager, AllocStatus
from vllm.sequence import SequenceGroup, Sequence
from vllm.utils import CacheLevel, Device

from vllm.config import CaptureConfig


class CaptureBlockSpaceManager(BlockSpaceManager):
    # TODO: Implement large page support
    def __init__(
        self,
        block_size: int,
        num_gpu_kv_blocks: int,
        num_gpu_i_blocks: int,
        num_host_kv_blocks: int,
        num_host_i_blocks: int,
        watermark: float = 0.01,
        large_block_size: int = 0,
    ):
        # NOTE: Capture doesn't support sliding_window and prefix-caching
        self.block_size = block_size
        self.num_gpu_kv_blocks = num_gpu_kv_blocks
        self.num_gpu_i_blocks = num_gpu_i_blocks
        self.num_host_kv_blocks = num_host_kv_blocks
        self.num_host_i_blocks = num_host_i_blocks
        self.large_block_size = large_block_size

        # ex) large_block_size = 256, block_size = 16
        if large_block_size == 0:
            self.allocator = CaptureUnifiedBlockAllocator(
                block_size,
                num_gpu_kv_blocks,
                num_gpu_i_blocks,
                num_host_kv_blocks,
                num_host_i_blocks,
                watermark,
            )

        else:
            self.allocator = CaptureUnifiedBigLittleAllocator(
                block_size=block_size,
                large_block_size=large_block_size,
                num_gpu_kv_blocks=num_gpu_kv_blocks,
                num_gpu_i_blocks=num_gpu_i_blocks,
                num_host_kv_blocks=num_host_kv_blocks,
                num_host_i_blocks=num_host_i_blocks,
            )

        # seq_id -> [CaptureBlock]
        self.block_tables: dict[int, CaptureBlockTable] = {}
        self.bl_block_tables: dict[int, CaptureBigLittleBlockTable] = {}

    def has_large_block(self):
        return self.large_block_size != 0

    def can_allocate(self, seq_group: SequenceGroup) -> AllocStatus:
        return self.allocator.can_allocate(seq_group)

    def allocate(self, seq_group: SequenceGroup):
        seq = seq_group.get_seq()

        if self.has_large_block():
            assert seq.seq_id not in self.bl_block_tables
            bl_block_table = self.allocator.allocate(seq)
            self.bl_block_tables[seq.seq_id] = bl_block_table

        else:
            assert seq.seq_id not in self.block_tables
            assert not (
                CaptureConstant().flag_allocate_by_round_robin
                and CaptureConstant().flag_allocate_by_balance
            )

            if CaptureConstant().flag_allocate_by_round_robin:
                block_table = self.allocator.allocate_by_round_robin(seq)
            elif CaptureConstant().flag_allocate_by_balance:
                block_table = self.allocator.allocate_by_balance(seq)
            else:
                block_table = self.allocator.allocate(seq)
            self.block_tables[seq.seq_id] = block_table

    def can_append_slots(self, seq_group: SequenceGroup = None) -> bool:
        if self.has_large_block():
            return self.allocator.can_append_slots(
                bl_block_table=self.bl_block_tables[seq_group.get_seq().seq_id]
            )

        return self.allocator.can_append_slots()

    def append_slots(
        self, seq_group: SequenceGroup, num_lookahead_slots: int = None
    ) -> None:
        seq = seq_group.get_seq()
        if self.has_large_block():
            self.allocator.append_slots(
                seq,
                bl_block_table=self.bl_block_tables[seq.seq_id],
            )
        else:
            assert not (
                CaptureConstant().flag_allocate_by_round_robin
                and CaptureConstant().flag_allocate_by_balance
            )

            if CaptureConstant().flag_allocate_by_round_robin:
                self.allocator.append_slots_by_round_robin(
                    seq, self.block_tables[seq.seq_id]
                )
            elif CaptureConstant().flag_allocate_by_balance:
                self.allocator.append_slots_by_balance(
                    seq, self.block_tables[seq.seq_id]
                )
            else:
                self.allocator.append_slots(seq, self.block_tables[seq.seq_id])

    def free(self, seq: Sequence) -> None:
        seq_id = seq.seq_id

        if self.has_large_block():
            if seq_id not in self.bl_block_tables:
                return

            self.allocator.free(self.bl_block_tables[seq_id])
            del self.bl_block_tables[seq_id]

        else:
            if seq_id not in self.block_tables:
                return

            self.allocator.free(self.block_tables[seq_id])
            del self.block_tables[seq_id]

    def get_block_table(self, seq: Sequence) -> CaptureBlockTable:
        if self.has_large_block():
            return self.bl_block_tables[seq.seq_id].get_block_table()
        return self.block_tables[seq.seq_id]

    def get_num_free_gpu_blocks(self) -> int:
        # TODO: implement
        return self.allocator.get_num_gpu_free_blocks()

    def get_num_free_cpu_blocks(self) -> int:
        # TODO: implement
        return self.allocator.get_num_host_free_blocks()

    def get_num_recompute_tokens(self, seq: Sequence) -> int:
        # TODO: implement
        if self.has_large_block():
            return (
                self.bl_block_tables[seq.seq_id].get_block_table().num_indirect_tokens
            )

        return self.block_tables[seq.seq_id].num_indirect_tokens

    def get_num_blocked_indirect_tokens(self, seq: Sequence) -> tuple[int, int]:
        # seq -> [num_blocked_recompute_tokens, num_blocked_load_kv_tokens]
        # This function measures recompute_buf usage.
        # To account for tokens to be generated in this iteration,
        # add block_size if the last block is an icache block.
        if self.has_large_block():
            block_table: CaptureBlockTable = self.bl_block_tables[
                seq.seq_id
            ].get_block_table()
        else:
            block_table: CaptureBlockTable = self.block_tables[seq.seq_id]

        num_recompute_tokens = block_table.num_indirect_act_tokens
        num_load_kv_tokens = block_table.num_indirect_kv_tokens

        if block_table.blocks[-1].is_act_block:
            num_recompute_tokens += self.block_size

        elif block_table.blocks[-1].is_host_kv_block:
            num_load_kv_tokens += self.block_size

        num_blocked_recompute_tokens = (
            math.ceil(num_recompute_tokens / float(self.block_size)) * self.block_size
        )
        num_blocked_load_kv_tokens = (
            math.ceil(num_load_kv_tokens / float(self.block_size)) * self.block_size
        )

        return num_blocked_recompute_tokens, num_blocked_load_kv_tokens

    ## The following are not implemented for capture
    def access_all_blocks_in_seq(self, seq: Sequence, now: float):
        raise NotImplementedError

    def mark_blocks_as_computed(self, seq_group: SequenceGroup):
        # The only need for mark block as computed is for prefix caching,
        # while currently we could determine whether one block is computed
        # or not by check whether it has content hash.
        # So this function is useless for block_v2.
        raise NotImplementedError

    def get_common_computed_block_ids(self, seqs: list[Sequence]) -> None:
        raise NotImplementedError

    def fork(self, parent_seq: Sequence, child_seq: Sequence) -> None:
        raise NotImplementedError

    def can_swap_in(
        self, seq_group: SequenceGroup, num_lookahead_slots: int
    ) -> AllocStatus:
        raise NotImplementedError

    def swap_in(
        self, seq_group: SequenceGroup, num_lookahead_slots: int
    ) -> list[tuple[int, int]]:
        raise NotImplementedError

    def can_swap_out(self, seq_group: SequenceGroup) -> bool:
        raise NotImplementedError

    def swap_out(self, seq_group: SequenceGroup) -> list[tuple[int, int]]:
        raise NotImplementedError


if __name__ == "__main__":
    block_size = 16
    num_gpu_kv_blocks = 2
    num_gpu_i_blocks = 2
    num_host_kv_blocks = 16
    num_host_i_blocks = 16
    large_block_size = 128

    KVControl().capture_config = CaptureConfig(flag_info=True)

    bm = CaptureBlockSpaceManager(
        block_size,
        num_gpu_kv_blocks,
        num_gpu_i_blocks,
        num_host_kv_blocks,
        num_host_i_blocks,
        watermark=0,
        large_block_size=large_block_size,
    )

    seq = Sequence(0, None, [0, 1, 2, 3], block_size=block_size)
    seq_group = SequenceGroup(0, [seq], 0.0)

    bm.allocate(seq_group)
