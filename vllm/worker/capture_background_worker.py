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

import torch.multiprocessing as mp
import torch

from vllm.core.capture_sparse_block_manager import CaptureSparseBlockManager
from vllm.utils import *


# def store_act_worker(
#     task_queue: mp.JoinableQueue,
#     event_act_stored: torch.cuda.Event,
#     host_caches: list[torch.Tensor],
# ):
#     # TODO: pass host_caches as host_i_cache_view
#     # host_i_cache_view = host_caches[layer_idx].view(
#     #         gpu_num_blocks * cache_block_size, icache_hidden_size
#     #     )
#     # host_dst_indices: torch.Tensor = None
#     while True:
#         task = task_queue.get()
#         if task is None:
#             task_queue.task_done()
#             break

#         layer_idx, host_buf, host_dst_indices, num_selected_tokens = task

#         # TODO: need to add sparse feature as well.
#         event_act_stored.synchronize()
#         host_caches[layer_idx].index_copy_(
#             0, host_dst_indices, host_buf[:num_selected_tokens]
#         )
#         task_queue.task_done()


def store_worker(
    is_prefill: bool,
    is_act: bool,
    event_act_stored: torch.cuda.Event,
    host_buf: torch.Tensor,
    host_caches: torch.Tensor,
    host_dst_indices: torch.Tensor,
    num_host_transfer_tokens: int,
):
    event_act_stored.synchronize()

    if is_act:
        host_caches.index_copy_(
            0, host_dst_indices, host_buf[:num_host_transfer_tokens]
        )

    else:
        host_caches[0].index_copy_(
            0, host_dst_indices, host_buf[0][:num_host_transfer_tokens]
        )
        host_caches[1].index_copy_(
            0, host_dst_indices, host_buf[1][:num_host_transfer_tokens]
        )
