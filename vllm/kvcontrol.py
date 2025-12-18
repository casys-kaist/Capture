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

from vllm._internal import BaseSingleTon, Colors, printwc
from vllm.config import *
from dataclasses import dataclass


@dataclass
class IterationLog:
    id: int = 0  # Which iteration number since start.
    time_ms: int = 0
    is_prefill: bool = True
    batch_size: int = 0


class KVControl(BaseSingleTon):
    def init(self):
        self.iter_logs: list[IterationLog] = []
        self.max_prefill_batch_size = 0
        self.max_decode_batch_size = 0
        self.min_decode_batch_size = None
        self.curr_iter = 0
        self.curr_mb_idx = 0  # only for vllm validation
        self.is_prefill = None
        self.last_batch_size = 0  # last scheduled batch size
        self.kv_start_col: int = 0

        self.model_config: "ModelConfig" = None
        self.cache_config: "CacheConfig" = None
        self.scheduler_config: "SchedulerConfig" = None
        self.parallel_config: "ParallelConfig" = None
        self.capture_config: "CaptureConfig" = None

        self.mb_sizes: list[int] = None

    def set_configs(
        self,
        model_config: "ModelConfig" = None,
        cache_config: "CacheConfig" = None,
        scheduler_config: "SchedulerConfig" = None,
        parallel_config: "ParallelConfig" = None,
        capture_config: "CaptureConfig" = None,
    ):
        self.model_config = model_config
        self.cache_config = cache_config
        self.scheduler_config = scheduler_config
        self.parallel_config = parallel_config
        self.capture_config = capture_config

        self.kv_start_col = (
            self.model_config.get_num_attention_heads(parallel_config)
            * self.model_config.get_head_size()
        )

    @property
    def enable_capture(self):
        return self.capture_config.enable_capture

    def add_iter_log(self, time_ms, is_prefill=None):
        if is_prefill is None:
            is_prefill = (
                self.is_prefill
            )  # If None, use value set by scheduler (set in schedule() function)
            # Note: This needs to change if using enable_chunked_prefill.

        self.iter_logs.append(
            IterationLog(
                id=len(self.iter_logs),
                time_ms=time_ms,
                is_prefill=is_prefill,
                batch_size=self.last_batch_size,
            )
        )

    def reset_iter_logs(self):
        self.iter_logs = []

    def next_iter(self):
        self.curr_iter += 1

    def set_last_batch_size(self, batch_size):
        # Store last scheduled batch_size from scheduler
        self.last_batch_size = batch_size

    def info(self, *args):
        if self.capture_config.flag_info:
            print(*args)

    def infowc(self, color, *args):
        if self.capture_config.flag_info:
            printwc(color, *args)

    def flag_tensor_save(self, after_profile, curr_iter, curr_layer):
        # print(self.capture_config.flag_validation)
        # print(self.capture_config.flag_tensor_save)
        # print(after_profile)
        # print()
        return (
            self.capture_config.flag_validation
            and self.capture_config.flag_tensor_save
            and after_profile
            # and curr_layer < 2
        )
