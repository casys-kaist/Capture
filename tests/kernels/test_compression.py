import random
import torch
import numpy as np
import pickle

try:
    from vllm._C import cache_ops

except ImportError:
    print("Import Error")


def test_icache_compression() -> None:
    torch.manual_seed(2093470239)
    test_input_num = 16
    test_input_dim = 4096

    # 3328, 3578
    dummy_icache = torch.randn(16000, 3578, device="cuda:0", dtype=torch.float16)
    mapping_table = torch.tensor(
        random.sample(range(16000), test_input_dim), device="cuda:0", dtype=torch.int32
    )

    # 3 MSBs of each element are 000
    dummy_input = torch.randint(
        0, 8191, (test_input_dim, 4096), device="cuda:0", dtype=torch.int16
    )
    dummy_input = dummy_input.view(dtype=torch.float16)
    dummy_input_out = torch.empty_like(dummy_input)
    dummy_input_clone = dummy_input.detach().cpu()

    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]

    events[0].record()
    cache_ops.store_icache(dummy_input, dummy_icache, mapping_table)
    events[1].record()
    cache_ops.load_icache(dummy_icache, dummy_input_out, mapping_table)
    events[2].record()

    torch.cuda.synchronize()

    store_time = events[0].elapsed_time(events[1])
    load_time = events[1].elapsed_time(events[2])
    print(f"store kernel time: {store_time} ms")
    print(f"load kernel time: {load_time} ms")

    # A = dummy_input_out.detach().cpu()
    # B = dummy_input_clone
    # print(A)
    # print(B)
    # print(dummy_icache)

    assert torch.equal(dummy_input_out.detach().cpu(), dummy_input_clone)


def test_decompress_activation():
    # random.seed(285893579032)
    # torch.manual_seed(285893579032)

    # float16 activation test
    non_exp_mask = 0b1000001111111111

    # act_file_path = "/root/capture/test-activations/I0-L0-B0-attn_input.pkl"
    # with open(act_file_path, "rb") as f:
    #     mb_act = pickle.load(f)
    # mb_act_orig = mb_act.clone()

    mb_act = torch.rand((512000, 4096), dtype=torch.float16, device="cuda")
    mb_act_orig = mb_act.clone()

    hidden_dim = mb_act.shape[1]
    max_model_len = 4096
    page_size = 8
    max_num_reqs = 512

    # seq_lens = [37, 81, 365, 383, 507, 644]
    seq_lens = [1024 for _ in range(500)]
    seq_lens_cumsum = np.cumsum(seq_lens).tolist()
    rbs_without_sp = []
    seq_lens_cumsum.insert(0, 0)
    num_recomp_batches = len(seq_lens)

    sp_col_indices = []
    sp_values = []
    sp_offsets = []
    row_ptrs = torch.zeros(
        (num_recomp_batches, max_model_len), dtype=torch.uint16, device="cuda"
    )

    for i in range(num_recomp_batches):
        rb_start = seq_lens_cumsum[i]
        rb_end = seq_lens_cumsum[i + 1]
        recomp_batch: torch.Tensor = mb_act[rb_start:rb_end, :]

        if i in rbs_without_sp:
            sp_offsets.append(0)
        else:
            # Generate random sparse matrix, whose shape is equal to recomp_batch.
            density = 0.01
            sp_mat = torch.randint(
                0, 31, recomp_batch.shape, dtype=torch.int8, device="cuda"
            )
            nz = int(sp_mat.shape[0] * sp_mat.shape[1] * (1.0 - density))
            zero_indices = torch.randperm(sp_mat.shape[0] * sp_mat.shape[1])[:nz]
            zero_indices = torch.stack(
                (zero_indices // sp_mat.shape[1], zero_indices % sp_mat.shape[1])
            )
            sp_mat[zero_indices[0], zero_indices[1]] = 0

            # Overwrite exps in sp_mat onto recomp_batch.
            recomp_batch = recomp_batch.view(torch.int16)
            nz_indices = sp_mat.nonzero(as_tuple=True)
            recomp_batch[nz_indices] = recomp_batch[nz_indices] & non_exp_mask
            recomp_batch[nz_indices] = recomp_batch[nz_indices] | (
                sp_mat[nz_indices].to(torch.int16) << 10
            )

            sp_mat = sp_mat.to_sparse_csr()
            csr_values = sp_mat.values().tolist()
            csr_col_indices = sp_mat.col_indices().tolist()
            csr_row_ptrs = sp_mat.crow_indices()

            # pad to page size
            pad_len = page_size - (len(csr_values) % page_size)
            csr_values.extend([0] * pad_len)
            csr_col_indices.extend([0] * pad_len)

            # record current page number before appending
            page_num = len(sp_values) // page_size
            sp_offsets.append(page_num)

            # append new csr metadata
            sp_values.extend(csr_values)
            sp_col_indices.extend(csr_col_indices)
            row_ptrs[i, 0 : csr_row_ptrs.shape[0]] = csr_row_ptrs

    act_buf = mb_act_orig
    act_buf_offsets = torch.tensor(seq_lens_cumsum, dtype=torch.int32, device="cuda")
    sp_values = torch.tensor(sp_values, dtype=torch.int8, device="cuda").reshape(
        -1, page_size
    )
    sp_col_indices = torch.tensor(
        sp_col_indices, dtype=torch.uint16, device="cuda"
    ).reshape(-1, page_size)

    sp_offsets.append(len(sp_values) // page_size)
    sp_offsets = torch.tensor(sp_offsets, dtype=torch.int, device="cuda")

    # Compare mb_act and kernel result.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    cache_ops.decompress_activation(
        act_buf, act_buf_offsets, sp_values, sp_col_indices, row_ptrs, sp_offsets
    )
    end.record()
    torch.cuda.synchronize()
    print(f"decompress kernel time: {start.elapsed_time(end)} ms")

    # act_buf = act_buf.cpu()
    assert torch.equal(mb_act, act_buf)


if __name__ == "__main__":
    # test_icache_compression()
    test_decompress_activation()
