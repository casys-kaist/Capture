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
from collections import namedtuple
from vllm.capture_constant import *
from vllm.capture_memory import *
from vllm.model_executor.capture_metadata import *


@dataclass
class CaptureCompressResult:
    """
    act_compressed: torch.Tensor
    - [B * N, E]
    - Activation tensor with exponent compressed as delta.

    values: torch.Tensor
    - Nonzero values of act_compressed exponent outliers.

    col_indices: torch.Tensor
    - Column indices of nonzero values.

    cnt_nonzeros: torch.Tensor
    - [B, N]
    - B: num_batches
    - N: max_num_tokens
    - cnt_nonzero[b][n] is the number of nonzeros for the n-th token in b-th batch

    num_values: torch.Tensor
    - [B]
    - B: num_batches
    - num_values[b] is the number of nonzeros in b-th batch
    """

    act_compressed: torch.Tensor
    values: torch.Tensor
    col_indices: torch.Tensor
    cnt_nonzeros: torch.Tensor
    num_values: torch.Tensor

    gpu_full_append_alloc: list[CaptureSparseBlockAllocResult]
    gpu_partial_append_alloc: list[CaptureSparseBlockAllocResult]
    host_alloc: list[CaptureSparseBlockAllocResult]


class CaptureCompressor:
    def __init__(self, is_comp=True):
        # num_micro_batches -> [num_recompute_batches, max_token_len]
        # Buffer used for compression.
        self.comp_exp_bufs: list[torch.Tensor] = None
        self.comp_act_bufs: list[torch.Tensor] = None
        self.start_token_indices: list[list[int]] = None
        self.num_tokens_tensors: list[torch.Tensor] = None
        self.dst_comp_exp_buf_copy_indices: list[torch.Tensor] = None
        self.src_comp_exp_buf_copy_indices: list[torch.Tensor] = None
        self.mask_comp_exp_buf_zeros: list[torch.Tensor] = None
        self.sids_tensor: list[torch.Tensor] = None
        self.act_compressed: list[torch.Tensor] = None  # buffer for store_icache

        const = CaptureConstant()

        # comp_act_pad is a buffer used to concatenate compressed activations linearly for storing into icache.
        # Has a fixed size of max_num_prefill_tokens.
        if is_comp:
            self.comp_act_ori_size_pad = torch.zeros(
                (
                    const.capture_config.max_num_prefill_tokens,
                    const.model_config.get_hidden_size(),
                ),
                dtype=torch.int16,
                device="cuda",
            )
            self.comp_act_comp_size_pad = torch.zeros(
                (
                    const.capture_config.max_num_prefill_tokens,
                    const.comp_hidden_size,
                ),
                dtype=torch.float16,
                device="cuda",
            )

        else:
            # Pad for storing decompressed data from load_icache
            self.decomp_act_pad = torch.zeros(
                (
                    const.capture_config.max_num_load_tokens,
                    const.model_config.get_hidden_size(),
                ),
                dtype=torch.int16,
                device="cuda",
            )

    def create(self, num_micro_batches: int):
        # Create compressor along with load/store creation
        self.comp_exp_bufs = [None for _ in range(num_micro_batches)]
        self.comp_act_bufs = [None for _ in range(num_micro_batches)]
        self.start_token_indices = [None for _ in range(num_micro_batches)]
        self.num_tokens_tensors = [None for _ in range(num_micro_batches)]
        self.dst_comp_exp_buf_copy_indices = [None for _ in range(num_micro_batches)]
        self.src_comp_exp_buf_copy_indices = [None for _ in range(num_micro_batches)]
        self.mask_comp_exp_buf_zeros = [None for _ in range(num_micro_batches)]
        self.sids_tensor = [None for _ in range(num_micro_batches)]

    def create_mb(
        self,
        mb_idx: int,
        num_recompute_batches: int,
        start_token_indices: list[int],
        num_tokens_list: list[int],
        sids: list[int],
        ori_hidden_size: int,
        capture_metadata: CaptureMetadata,
        is_comp=True,
    ):
        # vllm's hidden_states are stacked without padding for each request.
        # So we need to store start_token_index and num_tokens per request,
        # then separate them when needed.

        # icache_insert_metadata_list = capture_metadata.icache_insert_metadata_list

        self.start_token_indices[mb_idx] = start_token_indices
        self.sids_tensor[mb_idx] = torch.tensor(sids, device="cuda")
        self.num_tokens_tensors[mb_idx] = torch.tensor(num_tokens_list, device="cuda")
        max_num_tokens = max(num_tokens_list)

        # comp_exp_bufs is used for calculating exp mean.
        self.comp_exp_bufs[mb_idx] = torch.zeros(
            (num_recompute_batches, max_num_tokens, ori_hidden_size),
            dtype=torch.int16,
            device="cuda",
        )
        self.comp_act_bufs[mb_idx] = torch.zeros(
            (num_recompute_batches, max_num_tokens, ori_hidden_size),
            dtype=torch.int16,
            device="cuda",
        )

        # Extract exp from hidden_states to calculate exp mean,
        # then store compressed act converted to exp delta.
        # Create indices for all batches at once for parallel processing.
        # Mask all positions after num_tokens to exclude zeros when calculating mean.
        dst_indices: list[int] = []
        src_indices: list[int] = []
        mask_indices: list[int] = []
        for i in range(num_recompute_batches):
            start_token_idx = self.start_token_indices[mb_idx][i]
            num_tokens = self.num_tokens_tensors[mb_idx][i].item()
            dst_indices.extend(
                list(range(max_num_tokens * i, max_num_tokens * i + num_tokens))
            )
            src_indices.extend(
                list(range(start_token_idx, start_token_idx + num_tokens))
            )

            # Set to 0 to avoid storing GPU portion as sparse matrix
            # if is_comp:
            #     meta = icache_insert_metadata_list[i]
            #     mask_gpu_indices: list[int] = meta.gpu_token_indices
            #     # add max_num_tokens * i to each element
            #     adjusted_mask_gpu_indices = [
            #         index + (max_num_tokens * i) for index in mask_gpu_indices
            #     ]
            #     mask_indices.extend(adjusted_mask_gpu_indices)

            mask_indices.extend(
                list(range(max_num_tokens * i + num_tokens, max_num_tokens * (i + 1)))
            )

        self.dst_comp_exp_buf_copy_indices[mb_idx] = torch.tensor(
            dst_indices, device="cuda"
        )
        self.src_comp_exp_buf_copy_indices[mb_idx] = torch.tensor(
            src_indices, device="cuda"
        )
        self.mask_comp_exp_buf_zeros[mb_idx] = torch.tensor(mask_indices, device="cuda")

    def is_empty(self):
        return self.comp_exp_bufs is None

    def is_empty_mb(self, mb_idx: int):
        return self.comp_exp_bufs[mb_idx] is None

    def reset(self):
        self.comp_exp_bufs = None
        self.comp_act_bufs = None
        self.decode_comp_buf = None
        self.start_token_indices = None
        self.num_tokens_tensors = None
        self.dst_comp_exp_buf_copy_indices = None
        self.src_comp_exp_buf_copy_indices = None
        self.mask_comp_exp_buf_zeros = None
        self.sids_tensor = None

    def compress(
        self,
        layer_idx: int,
        mb_idx: int,
        act: torch.Tensor,
        capture_memory: CaptureMemory,
        capture_metadata: CaptureMetadata,
    ):
        # NOTE: This is a stateful function that stores mean_exp in
        # capture_memory.mean_exp_cache[layer_idx].
        const = CaptureConstant()
        ori_hidden_size = const.ori_hidden_size
        num_batches = len(capture_metadata.store.ind_cache_insert_metadata_list)

        if self.is_empty_mb(mb_idx):
            # recompute_batch_idx -> num_tokens (gpu+host)
            start_token_indices: list[int] = []
            num_tokens_list: list[int] = []
            sids: list[int] = []

            for i in range(num_batches):
                meta = capture_metadata.store.ind_cache_insert_metadata_list[i]
                start_token_idx = meta.start_token_idx
                num_tokens = meta.gpu_num_tokens + meta.host_num_tokens
                start_token_indices.append(start_token_idx)
                num_tokens_list.append(num_tokens)
                sids.append(meta.sid)

            self.create_mb(
                mb_idx=mb_idx,
                num_recompute_batches=num_batches,
                start_token_indices=start_token_indices,
                num_tokens_list=num_tokens_list,
                sids=sids,
                ori_hidden_size=ori_hidden_size,
                capture_metadata=capture_metadata,
            )

        mean_exp_cache: torch.Tensor = capture_memory.get_gpu_mean_exp_cache(
            layer_idx
        ).tensor
        sp_block_manager = capture_memory.get_sp_block_manager(layer_idx)

        comp_exp_buf = self.comp_exp_bufs[mb_idx]
        comp_exp_buf_flatten = comp_exp_buf.view(-1, ori_hidden_size)
        comp_act_buf = self.comp_act_bufs[mb_idx]
        comp_act_buf_flatten = comp_act_buf.view(-1, ori_hidden_size)
        comp_act_buf[:] = 0

        dst_comp_exp_buf_copy_indices = self.dst_comp_exp_buf_copy_indices[mb_idx]
        src_comp_exp_buf_copy_indices = self.src_comp_exp_buf_copy_indices[mb_idx]
        mask_comp_exp_buf_zeros = self.mask_comp_exp_buf_zeros[mb_idx]
        num_tokens_tensors = self.num_tokens_tensors[mb_idx]

        # comp_act_buf: A buffer for saving compressed activation
        # comp_exp_buf: A buffer for saving delta of activaiton exponent

        # comp_act_buf <- act.to(dtype=int16)
        # comp_exp_buf <- extract only exponent from the above act
        comp_act_buf_flatten.index_copy_(
            0,
            dst_comp_exp_buf_copy_indices,
            act[src_comp_exp_buf_copy_indices].view(dtype=torch.int16),
        )
        comp_exp_buf_flatten.index_copy_(
            0,
            dst_comp_exp_buf_copy_indices,
            act[src_comp_exp_buf_copy_indices].view(dtype=torch.int16),
        )
        comp_exp_buf_flatten = transform_act_to_exp(comp_exp_buf_flatten)

        # batch_idx -> mean (hidden_size)
        X_exp_means = (
            torch.sum(comp_exp_buf, dim=1) // num_tokens_tensors.view(num_batches, 1)
        ).to(dtype=torch.int8)
        mean_exp_cache.index_copy_(0, self.sids_tensor[mb_idx], X_exp_means)

        # After subtracting mean from each column of the batch,
        # mask positions beyond num_tokens with 0 in each batch.
        comp_exp_buf.sub_(
            X_exp_means.view(num_batches, 1, -1)
        )  # Create D_exp in-place
        if mask_comp_exp_buf_zeros.numel() != 0:
            comp_exp_buf_flatten[mask_comp_exp_buf_zeros] = 0

        D_exp = comp_exp_buf.clone()
        bias = const.sparse.bias
        mask_outlier = (D_exp < -bias) | ((bias + 1) < D_exp)
        D_exp[mask_outlier] = 0
        D_exp.add_(bias)

        # Indices where sign bit needs to be transferred from act
        mask_sign_insert = (comp_act_buf & const.sparse.mask_sign) != 0

        comp_act_buf = (D_exp << const.sparse.num_mantissa_bits) | (
            comp_act_buf & const.sparse.mask_mantissa
        )
        comp_act_buf[mask_sign_insert].bitwise_or_(const.sparse.comp_sign_bit)
        # At this point, compressed act is stored in comp_act_buf.

        # Concatenate comp_act_buf linearly for store_icache (remove padding)
        num_compressed_act_tokens = len(dst_comp_exp_buf_copy_indices)
        self.comp_act_ori_size_pad[:num_compressed_act_tokens] = comp_act_buf_flatten[
            dst_comp_exp_buf_copy_indices
        ]

        comp_exp_buf[~mask_outlier] = 0  # sparse exp
        comp_exp_buf = comp_exp_buf.to(
            dtype=torch.int8
        )  # TODO: Consider whether to use 'to' or 'view' here.

        values, col_indices, cnt_nonzeros, num_values = serialize_batched_sparse_act(
            act=comp_exp_buf
        )
        # These need to be sent to a thread for compression

        # sid -> list[alloc_result]
        alloc_results_list: list[list[CaptureSparseBlockAllocResult]] = []
        for i, sid in enumerate(self.sids_tensor[mb_idx]):
            alloc_results = sp_block_manager.allocate(
                sid.item(),
                num_values=num_values[i].item(),
                num_new_rows=num_tokens_tensors[i].item(),
            )
            alloc_results_list.append(alloc_results)

        # Separate alloc_results_list into GPU and host
        gpu_sp_block_alloc: list[CaptureSparseBlockAllocResult] = []
        host_sp_block_alloc: list[CaptureSparseBlockAllocResult] = []
        for alloc_results in alloc_results_list:
            for alloc_result in alloc_results:
                if alloc_result.cache_level == CacheLevel.GPU_I_CACHE:
                    gpu_sp_block_alloc.append(alloc_result)
                else:
                    host_sp_block_alloc.append(alloc_result)

        # Further separate GPU into full append and partial append
        gpu_full_append_alloc: list[CaptureSparseBlockAllocResult] = []
        gpu_partial_append_alloc: list[CaptureSparseBlockAllocResult] = []
        for alloc_result in gpu_sp_block_alloc:
            if alloc_result.is_full_append:
                gpu_full_append_alloc.append(alloc_result)
            else:
                gpu_partial_append_alloc.append(alloc_result)

        with NVTX("deserialize"):
            deserialize_batched_sparse_act(
                values, col_indices, cnt_nonzeros, num_values, num_tokens_tensors
            )

        return CaptureCompressResult(
            act_compressed=self.comp_act_ori_size_pad,
            values=values,
            col_indices=col_indices,
            cnt_nonzeros=cnt_nonzeros,
            num_values=num_values,
            gpu_full_append_alloc=gpu_full_append_alloc,
            gpu_partial_append_alloc=gpu_partial_append_alloc,
            host_alloc=host_sp_block_alloc,
        )


def transform_act_to_exp(act: torch.Tensor):
    # Extract and return only the exponent from activation tensor
    assert act.dtype == torch.int16
    hct = HeteroControl()
    const = CaptureConstant()

    mask_sign = 0x8000
    dtype = const.cache_dtype
    if dtype == torch.float16:
        num_exp_bits = 5
        num_comp_exp_bits = const.num_comp_exp_bits
        num_mantissa_bits = 10
        mask_without_exp = 0x83FF
        mask_mantissa = 0x3FF
        # X_exp = ((X_exp >> num_mantissa_bits) & 0x1F).to(torch.int16)

        # _(underscore) means in-place bitwise tensor operations
        act.bitwise_right_shift_(num_mantissa_bits)
        act.bitwise_and_(0x1F)

    elif dtype == torch.bfloat16:
        num_exp_bits = 8
        num_comp_exp_bits = const.num_comp_exp_bits
        num_mantissa_bits = 7
        mask_without_exp = 0x807F
        mask_mantissa = 0x7F
        # act.= ((act.>> num_mantissa_bits) & 0xFF).to(torch.int16)

        act.bitwise_right_shift_(num_mantissa_bits)
        act.bitwise_and_(0xFF)

    return act


def serialize_batched_sparse_act(
    act: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # act: [B, N, E]
    # Find indices and values of non-zero elements.
    non_zero_indices = torch.nonzero(act, as_tuple=False)

    # First dimension is the batch index.
    batch_indices = non_zero_indices[:, 0]
    row_indices = non_zero_indices[:, 1]
    col_indices = non_zero_indices[:, 2]

    values = act[batch_indices, row_indices, col_indices]

    col_indices = col_indices.to(dtype=torch.uint16)

    # cnt_nonzero: [B, N]. N is max_tokens
    # cnt_nonzero[b][n] is the number of nonzeros in the n-th token of the b-th batch
    cnt_nonzero = torch.count_nonzero(act, dim=2)

    # num_values: [B]
    # num_values[b] is the number of nonzeros in the b-th batch
    num_values = torch.sum(cnt_nonzero, dim=1)

    return values, col_indices, cnt_nonzero, num_values


CaptureCSR = namedtuple("CaptureCSR", ["values", "col_indices", "row_offsets"])


# def deserialize_batched_sparse_act(
#     values: torch.Tensor,
#     col_indices: torch.Tensor,
#     cnt_nonzero: torch.Tensor,
#     num_values: torch.Tensor,
#     num_tokens_list_tensor: torch.Tensor,
# ) -> CaptureCSR:
#     # deserialize serialized sparse act to CSR tensor.
#     # values: [sum of # of sparse values for all batched tokens]
#     # col_indices: [sum of # of sparse values for all batched tokens]
#     # cnt_nonzero: [B, N]
#     # num_values: [B]
#     csr_values = []
#     csr_indices = []
#     csr_row_offsets = []

#     offset = 0
#     for i in range(num_values.size(0)):
#         n = int(num_values[i])
#         csr_values.append(values[offset : offset + n])
#         csr_indices.append(col_indices[offset : offset + n])
#         row_offsets = [0]
#         num_tokens = min(cnt_nonzero[i].size(0), num_tokens_list_tensor[i].item())
#         for j in range(num_tokens):
#             row_offsets.append(cnt_nonzero[i][j].item() + row_offsets[-1])
#         csr_row_offsets.append(row_offsets)
#         offset += n

#     # csr_values: batch_idx -> [values]
#     # csr_indices: batch_idx -> [indices]
#     # csr_row_offsets: batch_idx -> [row_offsets]

#     return CaptureCSR(csr_values, csr_indices, csr_row_offsets)


def deserialize_batched_sparse_act(
    values: torch.Tensor,
    col_indices: torch.Tensor,
    cnt_nonzero: torch.Tensor,
    num_values: torch.Tensor,
    num_tokens_list_tensor: torch.Tensor,
) -> CaptureCSR:
    # Calculate batch size
    B = num_values.size(0)

    # Initialize tensor lists for CSR values and indices
    csr_values = []
    csr_indices = []
    csr_row_offsets = []

    # Cumulative sum for offset calculation
    offsets = torch.cumsum(num_values, dim=0)
    offsets = torch.cat([torch.tensor([0], device=offsets.device), offsets[:-1]])

    # Convert CSR values to tensor list
    for i in range(B):
        n = num_values[i].item()
        start = offsets[i]
        end = start + n
        csr_values.append(values[start:end])
        csr_indices.append(col_indices[start:end])

        # Calculate row offsets
        num_tokens = min(cnt_nonzero[i].size(0), num_tokens_list_tensor[i].item())
        row_offsets = torch.zeros(
            num_tokens + 1, dtype=torch.int32, device=values.device
        )
        if num_tokens > 0:
            row_offsets[1:] = torch.cumsum(cnt_nonzero[i][:num_tokens], dim=0)
        csr_row_offsets.append(row_offsets)

    return CaptureCSR(csr_values, csr_indices, csr_row_offsets)
