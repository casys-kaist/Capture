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

from vllm.capture_constant import *
from vllm.core.capture_block_manager import CaptureBlockSpaceManager
from vllm.sequence import SequenceGroup
from vllm.core.scheduler import SchedulerRunningOutputs, ScheduledSequenceGroup


class CaptureBinItem:
    def __init__(self):
        self.num_act_blocks: int = 0
        self.num_kv_blocks: int = 0
        self.seq_group: SequenceGroup = None


class CaptureBin:
    def __init__(self):
        const = CaptureConstant()
        self.model_name = const.capture_config.model_name
        self.max_num_act_blocks: int = const.max_num_load_act_tokens // const.block_size
        self.max_num_kv_blocks: int = const.max_num_load_kv_tokens // const.block_size
        self.num_act_blocks: int = 0
        self.num_kv_blocks: int = 0

        self.items: list[CaptureBinItem] = []

    def can_append(self, item: CaptureBinItem):
        return (
            self.num_act_blocks + item.num_act_blocks <= self.max_num_act_blocks
        ) and (self.num_kv_blocks + item.num_kv_blocks <= self.max_num_kv_blocks)

    def append(self, item: CaptureBinItem):
        self.num_act_blocks += item.num_act_blocks
        self.num_kv_blocks += item.num_kv_blocks
        self.items.append(item)

    def get_bin_balance(self) -> float:
        balance = self.time_recompute / self.time_load_kv
        if balance < 1:
            balance = 1 / balance
        return balance

    def get_next_bin_balance(self, item: CaptureBinItem) -> float:
        time_recompute = T_recompute_ms(
            self.model_name, self.num_act_blocks + item.num_act_blocks
        )
        time_load_kv = T_load_kv_ms(
            self.model_name, self.num_kv_blocks + item.num_kv_blocks
        )
        balance = time_recompute / time_load_kv
        if balance < 1:
            balance = 1 / balance
        return balance

    @property
    def time_recompute(self):
        return T_recompute_ms(self.model_name, self.num_act_blocks)

    @property
    def time_load_kv(self):
        return T_load_kv_ms(self.model_name, self.num_kv_blocks)

    @property
    def num_items(self):
        return len(self.items)


class CaptureBinPacker:
    def __init__(self):
        pass

    def pack(
        self, seq_groups: list[SequenceGroup], block_manager: CaptureBlockSpaceManager
    ) -> tuple[int, list[SchedulerRunningOutputs]]:
        const = CaptureConstant()

        items: list[CaptureBinItem] = []
        for seq_group in seq_groups:
            item = CaptureBinItem()
            num_recompute_tokens, num_load_kv_tokens = (
                block_manager.get_num_blocked_indirect_tokens(seq_group.get_seq())
            )
            item.num_act_blocks = num_recompute_tokens // const.block_size
            item.num_kv_blocks = num_load_kv_tokens // const.block_size
            item.seq_group = seq_group
            items.append(item)

        bins = [CaptureBin()]

        for item in items:
            best_bin = None
            best_balance = None
            for bin in bins:
                if bin.can_append(item):
                    balance = bin.get_next_bin_balance(item)
                    # balance has minimum value of 1. Smaller is better.
                    if best_balance is None or balance < best_balance:
                        best_bin = bin
                        best_balance = balance

            if best_bin is None:
                best_bin = CaptureBin()
                bins.append(best_bin)

            best_bin.append(item)

        micro_batches: list[SchedulerRunningOutputs] = []
        gen_batch_size: int = 0

        for bin in bins:
            decode_seq_groups: list[SequenceGroup] = []
            for item in bin.items:
                decode_seq_groups.append(item.seq_group)
            micro_batches.append(
                SchedulerRunningOutputs(
                    decode_seq_groups=decode_seq_groups,
                )
            )
            gen_batch_size += len(decode_seq_groups)

        return gen_batch_size, micro_batches
