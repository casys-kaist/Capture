#include <torch/extension.h>
#include <algorithm>
#include "dispatch_utils.h"

#define CEILING(x, y) (((x) + (y) - 1) / (y))

#define TOKENS_PER_TB_LDST 2
#define TOKENS_PER_TB_DECOMP 4

namespace vllm {

template <typename scalar_t, int BIT_WIDTH>
__global__ void store_icache_kernel(scalar_t* input_tensor,
                                    scalar_t* icache,
                                    int* mapping_table,
                                    int seq_len,
                                    int input_stride,
                                    int icache_stride) {
    int token_idx = blockIdx.x * TOKENS_PER_TB_LDST + threadIdx.y;
    if (token_idx >= seq_len) {
        __syncthreads();
        return;
    }

    int cache_idx = token_idx;
    int shift_amnt;
    int start, end;
    int chunk_idx;

    int num_total_chunks;
    int iter_num;

    extern __shared__ char array_store[];
    uint8_t* shmem = reinterpret_cast<uint8_t*>(array_store);
    uint8_t* out_shmem;

    uint16_t *input_chunk, *icache_chunk;

    uint16_t raw[8];

    icache_chunk = reinterpret_cast<uint16_t*>(icache) +
                   cache_idx * icache_stride;  // pointing to start of the row

    num_total_chunks = input_stride / 8;
    iter_num = CEILING(num_total_chunks, blockDim.x);

    for (int iter = 0; iter < iter_num; iter++) {
        chunk_idx = (blockDim.x * iter) + threadIdx.x;
        if (chunk_idx < num_total_chunks) {
            input_chunk = reinterpret_cast<uint16_t*>(input_tensor) + token_idx * input_stride +
                          chunk_idx * 8;

            for (int i = 0; i < 2; i++) {
                ushort4 tmp = *reinterpret_cast<ushort4*>(input_chunk + i * 4);
                raw[i * 4 + 0] = tmp.x;
                raw[i * 4 + 1] = tmp.y;
                raw[i * 4 + 2] = tmp.z;
                raw[i * 4 + 3] = tmp.w;
            }

            out_shmem = shmem + input_stride * BIT_WIDTH / 8 * threadIdx.y + BIT_WIDTH * chunk_idx;

            for (int i = 0; i < BIT_WIDTH; i++) {
                start = 8 * i / BIT_WIDTH;
                end = (8 * (i + 1) - 1) / BIT_WIDTH;
                uint8_t tmp = 0;
                for (int j = start; j <= end; j++) {
                    shift_amnt = 8 * (i + 1) - BIT_WIDTH * (j + 1);
                    tmp |= (shift_amnt > 0) ? raw[j] << shift_amnt : raw[j] >> (-1 * shift_amnt);
                }
                out_shmem[i] = tmp;
            }
        }
    }

    __syncthreads();

    // Now shmem has (TOKENS_PER_TB_LDST * emb_dim * BIT_WIDTH / 8) bytes of data.
    // We need to devide it and allocate to each thread to store in global memory.
    num_total_chunks = input_stride / 128 * BIT_WIDTH;
    iter_num = CEILING(num_total_chunks, blockDim.x);

    for (int iter = 0; iter < iter_num; iter++) {
        chunk_idx = (blockDim.x * iter) + threadIdx.x;
        if (chunk_idx < num_total_chunks) {
            uint4 tmp =
                *(reinterpret_cast<uint4*>(shmem + input_stride * BIT_WIDTH / 8 * threadIdx.y) +
                  chunk_idx);
            *(reinterpret_cast<uint4*>(icache_chunk) + chunk_idx) = tmp;
        }
    }
}

template <typename scalar_t, int BIT_WIDTH>
__global__ void load_icache_kernel(scalar_t* icache,
                                   scalar_t* input_tensor,
                                   int* mapping_table,
                                   int seq_len,
                                   int input_stride,
                                   int icache_stride) {
    int token_idx = blockIdx.x * TOKENS_PER_TB_LDST + threadIdx.y;
    if (token_idx >= seq_len) {
        __syncthreads();
        return;
    }

    int cache_idx = token_idx;
    int shift_amnt;
    int start, end;
    int chunk_idx;

    int num_total_chunks;
    int iter_num;

    extern __shared__ char array_load[];
    uint8_t* shmem = reinterpret_cast<uint8_t*>(array_load);
    uint8_t* out_shmem;

    uint16_t *input_chunk, *icache_chunk;

    uint16_t raw[8];

    icache_chunk = reinterpret_cast<uint16_t*>(icache) +
                   cache_idx * icache_stride;  // pointing to start of the row

    num_total_chunks = input_stride / 128 * BIT_WIDTH;
    iter_num = CEILING(num_total_chunks, blockDim.x);

    for (int iter = 0; iter < iter_num; iter++) {
        chunk_idx = (blockDim.x * iter) + threadIdx.x;
        if (chunk_idx < num_total_chunks) {
            uint4 tmp = *(reinterpret_cast<uint4*>(icache_chunk) + chunk_idx);
            *(reinterpret_cast<uint4*>(shmem + input_stride * BIT_WIDTH / 8 * threadIdx.y) +
              chunk_idx) = tmp;
        }
    }

    __syncthreads();

    // Perform decompression on registers
    constexpr uint16_t mask = (1 << BIT_WIDTH) - 1;

    num_total_chunks = input_stride / 8;
    iter_num = CEILING(num_total_chunks, blockDim.x);

    for (int iter = 0; iter < iter_num; iter++) {
        chunk_idx = (blockDim.x * iter) + threadIdx.x;
        if (chunk_idx < num_total_chunks) {
            out_shmem = shmem + input_stride * BIT_WIDTH / 8 * threadIdx.y + BIT_WIDTH * chunk_idx;

            for (int i = 0; i < 8; i++) {
                start = BIT_WIDTH * i / 8;
                end = (BIT_WIDTH * (i + 1) - 1) / 8;
                uint16_t tmp = 0;
                for (int j = start; j <= end; j++) {
                    shift_amnt = 8 * (j + 1) - BIT_WIDTH * (i + 1);
                    tmp |= (shift_amnt > 0) ? out_shmem[j] >> shift_amnt
                                            : out_shmem[j] << (-1 * shift_amnt);
                }
                tmp &= mask;
                raw[i] = tmp;
            }

            input_chunk = reinterpret_cast<uint16_t*>(input_tensor) + token_idx * input_stride +
                          chunk_idx * 8;

            // Store raw value to global memory
            for (int i = 0; i < 2; i++) {
                ushort4 tmp;
                tmp.x = raw[i * 4 + 0];
                tmp.y = raw[i * 4 + 1];
                tmp.z = raw[i * 4 + 2];
                tmp.w = raw[i * 4 + 3];
                *reinterpret_cast<ushort4*>(input_chunk + i * 4) = tmp;
            }
        }
    }
}

template <typename scalar_t>
__global__ void decompress_activation_kernel(
    scalar_t* act_buf,      // [num_tokens, H]
    int* act_buf_offsets,   // [num_recomp_batches + 1]
    int8_t* sp_values,      // [max_entries, page_size]
    uint16_t* sp_cols,      // [max_entries, page_size]
    uint16_t* sp_row_ptrs,  // [num_recomp_batches, max_model_len]
    int* sp_offsets,        // [num_recomp_batches + 1]
    int num_recomp_batches,
    int num_tokens,
    int sp_page_size,
    int hidden_dim,
    int max_model_len,
    int num_mantissa_bits) {
    int token_idx = blockDim.y * blockIdx.x + threadIdx.y;

    if (token_idx >= num_tokens) {
        __syncthreads();
        return;
    }

    extern __shared__ char array_decomp[];

    // First we need to identify which recomp_buf current token belongs to.
    // Scan act_buf_offsets to find i such that
    // act_buf_offsets[i] <= token_idx < act_buf_offsets[i + 1].
    int* recomp_batch_idx_board = reinterpret_cast<int*>(array_decomp);
    int* board_my_pos = recomp_batch_idx_board + threadIdx.y;

    for (int i = 0; i < CEILING(num_recomp_batches, blockDim.x); i++) {
        int idx = blockDim.x * i + threadIdx.x;
        if (idx < num_recomp_batches) {
            if ((act_buf_offsets[idx] <= token_idx) && (token_idx < act_buf_offsets[idx + 1])) {
                *board_my_pos = idx;
                break;
            }
        }
    }
    __syncthreads();

    int recomp_batch_idx = *board_my_pos;

    // Load slice of act_buf into shared mem (exp only).
    uint16_t* act_token_casted = reinterpret_cast<uint16_t*>(act_buf) + hidden_dim * token_idx;
    int8_t* exps_pad = reinterpret_cast<int8_t*>(array_decomp) + hidden_dim * threadIdx.y;

    for (int i = 0; i < hidden_dim / (4 * blockDim.x); i++) {
        int offset = 4 * (blockDim.x * i + threadIdx.x);

        short4 acts = *reinterpret_cast<short4*>(act_token_casted + offset);
        char4 exps;
        // TODO(hbkim): Handle bfloat16 too
        exps.x = (short)(acts.x >> 10) & 0x1f;
        exps.y = (short)(acts.y >> 10) & 0x1f;
        exps.z = (short)(acts.z >> 10) & 0x1f;
        exps.w = (short)(acts.w >> 10) & 0x1f;
        *reinterpret_cast<char4*>(exps_pad + offset) = exps;
    }
    __syncthreads();

    // Identify start/end ptrs in contiguous val/col array
    int tok_offset_in_rb = token_idx - act_buf_offsets[recomp_batch_idx];
    uint16_t* row_ptrs_for_rb = sp_row_ptrs + max_model_len * recomp_batch_idx;
    int ptr_start = (int)row_ptrs_for_rb[tok_offset_in_rb];
    int ptr_end = (int)row_ptrs_for_rb[tok_offset_in_rb + 1];

    int sp_offset = sp_offsets[recomp_batch_idx];
    int8_t* sp_vals_for_rb = sp_values + sp_page_size * sp_offset;
    uint16_t* sp_cols_for_rb = sp_cols + sp_page_size * sp_offset;

    // Populate outlier exps.
    uint16_t exp_mask = ((1 << (15 - num_mantissa_bits)) - 1) << num_mantissa_bits;

    for (int i = 0; i < CEILING(ptr_end - ptr_start, blockDim.x); i++) {
        int offset = ptr_start + blockDim.x * i + threadIdx.x;
        if (offset < ptr_end) {
            int8_t exp_val = sp_vals_for_rb[offset];
            uint16_t col = sp_cols_for_rb[offset];
            *(exps_pad + col) = exp_val;
        }
    }
    __syncthreads();

    // Apply decompressed exps.
    for (int i = 0; i < hidden_dim / (4 * blockDim.x); i++) {
        int offset = 4 * (blockDim.x * i + threadIdx.x);

        short4 acts = *reinterpret_cast<short4*>(act_token_casted + offset);
        char4 exps = *reinterpret_cast<char4*>(exps_pad + offset);

        acts.x = (acts.x & (~exp_mask)) | (((uint16_t)exps.x) << num_mantissa_bits);
        acts.y = (acts.y & (~exp_mask)) | (((uint16_t)exps.y) << num_mantissa_bits);
        acts.z = (acts.z & (~exp_mask)) | (((uint16_t)exps.z) << num_mantissa_bits);
        acts.w = (acts.w & (~exp_mask)) | (((uint16_t)exps.w) << num_mantissa_bits);

        *reinterpret_cast<short4*>(act_token_casted + offset) = acts;
    }
}

}  // namespace vllm

void store_icache(torch::Tensor& input,         // [in]
                  torch::Tensor& icache,        // [out]
                  torch::Tensor& mapping_table  // [in]
) {
    int seq_len = input.size(0);
    assert(mapping_table.size(0) == seq_len);

    int emb_dim = input.size(1);
    int input_stride = input.stride(0);
    int icache_stride = icache.stride(0);

    dim3 grid(CEILING(seq_len, TOKENS_PER_TB_LDST));
    dim3 block(std::min(emb_dim / 8, 512), TOKENS_PER_TB_LDST);
    int shmem_size = TOKENS_PER_TB_LDST * emb_dim * 14 / 8;

    VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "store_icache_kernel", [&] {
        vllm::store_icache_kernel<scalar_t, 14><<<grid, block, shmem_size>>>(
            input.data_ptr<scalar_t>(), icache.data_ptr<scalar_t>(), mapping_table.data_ptr<int>(),
            seq_len, input_stride, icache_stride);
    });
}

void load_icache(torch::Tensor& icache,        // [in]
                 torch::Tensor& input,         // [out]
                 torch::Tensor& mapping_table  // [in]
) {
    int seq_len = input.size(0);
    assert(mapping_table.size(0) == seq_len);

    int emb_dim = input.size(1);
    int input_stride = input.stride(0);
    int icache_stride = icache.stride(0);

    dim3 grid(CEILING(seq_len, TOKENS_PER_TB_LDST));
    dim3 block(std::min(emb_dim / 8, 512), TOKENS_PER_TB_LDST);
    int shmem_size = TOKENS_PER_TB_LDST * emb_dim * 14 / 8;

    VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "load_icache_kernel", [&] {
        vllm::load_icache_kernel<scalar_t, 14><<<grid, block, shmem_size>>>(
            icache.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), mapping_table.data_ptr<int>(),
            seq_len, input_stride, icache_stride);
    });
}

void decompress_activation(torch::Tensor& act_buf,
                           torch::Tensor& act_buf_offset,
                           torch::Tensor& sp_value_pages,
                           torch::Tensor& sp_idx_pages,
                           torch::Tensor& row_ptrs,
                           torch::Tensor& sp_offset) {
    int num_reqs = act_buf_offset.size(0) - 1;
    int num_tokens = act_buf.size(0);
    int sp_page_size = sp_value_pages.size(1);
    int hidden_dim = act_buf.size(1);
    int max_model_len = row_ptrs.size(1);
    int num_mantissa_bits = (act_buf.dtype() == torch::kFloat16) ? 10 : 7;
    int shmem_size = TOKENS_PER_TB_DECOMP * hidden_dim * sizeof(uint8_t);

    dim3 grid(CEILING(num_tokens, TOKENS_PER_TB_DECOMP));
    dim3 block(512 / TOKENS_PER_TB_DECOMP, TOKENS_PER_TB_DECOMP);

    VLLM_DISPATCH_FLOATING_TYPES(act_buf.scalar_type(), "decompress_activation_kernel", [&] {
        vllm::decompress_activation_kernel<scalar_t><<<grid, block, shmem_size>>>(
            act_buf.data_ptr<scalar_t>(), act_buf_offset.data_ptr<int>(),
            sp_value_pages.data_ptr<int8_t>(), sp_idx_pages.data_ptr<uint16_t>(),
            row_ptrs.data_ptr<uint16_t>(), sp_offset.data_ptr<int>(), num_reqs, num_tokens,
            sp_page_size, hidden_dim, max_model_len, num_mantissa_bits);
    });
}
