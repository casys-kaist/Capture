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

from dataclasses import dataclass
from vllm._internal import BaseSingleTon, Colors, printwc
import torch
from tqdm import tqdm

from vllm.core.capture_sparse_block_manager import *
from vllm.hetero import *
from vllm.types import *
from vllm.kvcontrol import *

from vllm.worker.capture_background_worker import *
import concurrent.futures


class WorkerControl(BaseSingleTon):
    def init(self):
        self.after_profile = False

        # for vllm validation
        self.curr_iter = 0
        self.curr_layer = 0

    # NOTE: Currently using KVControl().reset_iter() instead.
    def reset_iter(self):
        self.curr_iter = 0

    def next_iter(self):
        self.curr_iter += 1

    def reset_layer(self):
        self.curr_layer = 0

    def next_layer(self):
        self.curr_layer += 1


class HeteroControl(BaseSingleTon):
    def init(self):
        # params stores model weights on host memory
        ctrl = KVControl()
        self.params: list[HeteroModelLayer] = None
        self.gpu_wgt_buf: tuple[HeteroModelLayer, HeteroModelLayer] = None
        self.r_kv_pad: torch.Tensor = None

        # self.worker_act_store: list[mp.Process] = [None for _ in range(2)]
        # self.worker_act_store_task_queue: list[mp.JoinableQueue] = [
        #     None for _ in range(2)
        # ]

        self.worker_act_store: list[concurrent.futures.ThreadPoolExecutor] = []
        self.worker_kv_store: list[concurrent.futures.ThreadPoolExecutor] = []
        self.worker_act_store_futures: list[concurrent.futures.Future] = []
        self.worker_kv_store_futures: list[concurrent.futures.Future] = []
        for i in range(2):
            self.worker_act_store.append(
                concurrent.futures.ThreadPoolExecutor(max_workers=1)
            )
            self.worker_kv_store.append(
                concurrent.futures.ThreadPoolExecutor(max_workers=1)
            )
            self.worker_act_store_futures.append(None)
            self.worker_kv_store_futures.append(None)

        self.num_pipes = 2
        self.events_act_loaded: list[torch.cuda.Event] = [
            None for _ in range(self.num_pipes)
        ]
        self.events_kv_loaded: list[torch.cuda.Event] = [
            None for _ in range(self.num_pipes)
        ]

        # NOTE: Currently both act and kv call store and record to events_act_stored.
        self.events_act_stored: list[torch.cuda.Event] = [
            None for _ in range(ctrl.capture_config.max_num_micro_batches)
        ]
        self.events_hidden_states_ready: torch.cuda.Event = (
            None  # Whether the activation buffer for this layer is ready
        )
        self.events_wgt_qkv_loaded: list[torch.cuda.Event] = [None for _ in range(2)]
        self.events_wgt_loaded: list[torch.cuda.Event] = [None for _ in range(2)]
        self.events_recompute_done: list[torch.cuda.Event] = [
            None for _ in range(self.num_pipes)
        ]
        self.events_layer_norm_done: list[torch.cuda.Event] = [None for _ in range(2)]
        self.events_qkv_done: list[torch.cuda.Event] = [None for _ in range(2)]
        self.events_attn_done: list[torch.cuda.Event] = [None for _ in range(2)]
        self.events_forward_done: list[list[torch.cuda.Event]] = [
            [None for _ in range(ctrl.capture_config.max_num_micro_batches)]
            for _ in range(2)
        ]  # number of weight buffers (2) * num_micro_batches

        # self.event_time_forward_start: torch.cuda.Event = None
        # self.event_time_forward_end: torch.cuda.Event = None

        self.stream_act_load: torch.cuda.Stream = None
        self.stream_act_store: torch.cuda.Stream = None
        self.stream_wgt_load: torch.cuda.Stream = None
        self.stream_recompute: torch.cuda.Stream = None
        self.stream_forward: torch.cuda.Stream = None

        self.stream_pcie: torch.cuda.Stream = None
        self.stream_store: torch.cuda.Stream = None
        self.stream_compute: torch.cuda.Stream = None

        # For compressions:
        self.flag_compression = None
        self.num_ori_exp_bits: int = 0
        self.num_comp_exp_bits: int = 0
        self.num_comp_dtype_bits = 0
        self.ori_hidden_size: int = 0
        self.comp_hidden_size: int = 0
        self.sp_block_managers: list[CaptureSparseBlockManager] = None

        # self.prefill_comp_buf: CompressBuffer = CompressBuffer()
        # self.decode_comp_buf: CompressBuffer = CompressBuffer()

    def create_weight_table(self, num_layers: int):
        self.params = [HeteroModelLayer() for _ in range(num_layers)]

    def set_gpu_wgt_ratio(self, gpu_wgt_ratio: float):
        for layer_id in tqdm(range(len(self.params))):
            self.params[layer_id].set_gpu_wgt_ratio(gpu_wgt_ratio)

    def get_gpu_wgt_size(self):
        dtype_bytes = 2
        return sum([layer.get_gpu_wgt_size(dtype_bytes) for layer in self.params])

    def set_load_ranges(
        self, num_micro_batches: int, recomp_tokens_ratios: list[float]
    ):
        for layer_id in range(len(self.params)):
            self.params[layer_id].set_load_ranges(
                num_micro_batches, recomp_tokens_ratios
            )

    def load_weight(
        self,
        layer_id: int,
        num_micro_batches: int,
        curr_micro_batch: int,
        profile_step_rate=None,
    ):
        curr_buf_idx = layer_id % 2
        self.gpu_wgt_buf[curr_buf_idx].copy_from(
            self.params[layer_id],
            stream=self.stream_pcie,
            num_micro_batches=num_micro_batches,
            curr_micro_batch=curr_micro_batch,
            event_wgt_qkv_loaded=self.events_wgt_qkv_loaded[curr_buf_idx],
            event_wgt_loaded=self.events_wgt_loaded[curr_buf_idx],
            profile_step_rate=profile_step_rate,
        )

    def get_curr_wgt_buf(self, layer_idx: int) -> HeteroModelLayer:
        return self.gpu_wgt_buf[layer_idx % 2]

    def is_gpu_wgt(self, layer_idx: int) -> bool:
        # Currently comparing using w_qkv, but may need to check other weights too
        return self.params[layer_idx].w_qkv.type == HeteroTensorType.WGT_GPU
