import torch


def serialize_batched_sparse_act(act: torch.Tensor):
    # act: [B, N, E]
    # Find indices and values of non-zero elements
    non_zero_indices = torch.nonzero(act, as_tuple=False)

    # First dimension is batch index
    batch_indices = non_zero_indices[:, 0]
    row_indices = non_zero_indices[:, 1]
    col_indices = non_zero_indices[:, 2]

    values = act[batch_indices, row_indices, col_indices]

    # cnt_nonzero: [B, N]. N is max_tokens
    # cnt_nonzero[b][n] is the number of nonzero elements in the n-th token of the b-th batch
    cnt_nonzero = torch.count_nonzero(act, dim=2)

    # num_values: [B]
    # num_values[b] is the number of nonzero elements in the b-th batch
    num_values = torch.sum(cnt_nonzero, dim=1)

    return values, col_indices, cnt_nonzero, num_values


def deserialize_batched_sparse_act(
    values: torch.Tensor,
    col_indices: torch.Tensor,
    cnt_nonzero: torch.Tensor,
    num_values: torch.Tensor,
    num_tokens_list: list[int],
):
    # Deserialize serialized sparse act to CSR tensor
    # values: [sum of # of sparse values for all batched tokens]
    # col_indices: [sum of # of sparse values for all batched tokens]
    # cnt_nonzero: [B, N]. N is max_tokens
    # num_values: [B]
    csr_values = []
    csr_indices = []
    csr_row_offsets = []

    offset = 0
    for i in range(num_values.size(0)):
        n = int(num_values[i])
        csr_values.append(values[offset : offset + n])
        csr_indices.append(col_indices[offset : offset + n])
        row_offsets = [0]
        for j in range(min(cnt_nonzero[i].size(0), num_tokens_list[i])):
            row_offsets.append(cnt_nonzero[i][j].item() + row_offsets[-1])
        csr_row_offsets.append(row_offsets)
        offset += n

    return csr_values, csr_indices, csr_row_offsets


def csr_format_pytorch(act):
    # Move tensor to GPU
    tensor = tensor.cuda()

    # Input is [B, N, E] tensor

    # Find indices and values of non-zero elements
    non_zero_indices = torch.nonzero(tensor, as_tuple=False)

    # First dimension is batch index
    batch_indices = non_zero_indices[:, 0]
    row_indices = non_zero_indices[:, 1]
    col_indices = non_zero_indices[:, 2]

    values = tensor[batch_indices, row_indices, col_indices]

    # cnt_nonzero: [B, N]. N is max_tokens
    # cnt_nonzero[b][n] is the number of nonzero elements in the n-th token of the b-th batch
    cnt_nonzero = torch.count_nonzero(tensor, dim=2)

    # num_values: [B]
    # num_values[b] is the number of nonzero elements in the b-th batch
    num_values = torch.sum(cnt_nonzero, dim=1)

    print(f"cnt_nonzero ({cnt_nonzero.shape})")
    print(cnt_nonzero)
    print()

    print(f"num_values ({num_values.shape})")
    print(num_values)
    print()

    print(f"values ({values.shape})")
    print(values)
    print()

    print(f"col_indices ({col_indices.shape})")
    print(col_indices)
    print()

    csr_values = []
    csr_indices = []
    csr_row_offsets = []

    offset = 0
    for i in range(tensor.size(0)):
        n = int(num_values[i])
        csr_values.append(values[offset : offset + n])
        csr_indices.append(col_indices[offset : offset + n])
        row_offsets = [0]
        for j in range(cnt_nonzero[i].size(0)):
            row_offsets.append(cnt_nonzero[i][j].item() + row_offsets[-1])
        csr_row_offsets.append(row_offsets)
        offset += n

    print(cnt_nonzero)
    print(num_values)

    print(csr_values)
    print(csr_indices)
    print(csr_row_offsets)


if __name__ == "__main__":
    # Example input
    # A = torch.tensor(
    #     [
    #         [[1, 0, 0], [0, 2, 2], [0, 0, 3], [0, 0, 0]],
    #         [[0, 0, 0], [5, 0, 6], [0, 0, 0], [0, 0, 1]],
    #     ]
    # )

    num_tokens_list = [70, 60, 50, 40, 30, 1]
    A = torch.rand((6, 100, 4096), device="cuda")

    for i in range(A.size(0)):
        A[i, num_tokens_list[i] :, :] = 0

    values, col_indices, cnt_nonzero, num_values = serialize_batched_sparse_act(
        A.cuda()
    )
    csr_values, csr_indices, csr_row_offsets = deserialize_batched_sparse_act(
        values, col_indices, cnt_nonzero, num_values, num_tokens_list
    )

    for i in range(A.size(0)):
        csr = A[i][: num_tokens_list[i]].to_sparse_csr()
        sol_values = csr.values()
        sol_indices = csr.col_indices()
        sol_row_offsets = csr.crow_indices()

        print(f"values: {csr_values[i]}")
        print(f"sol_values: {sol_values}")
        print()

        print(f"indices: {csr_indices[i]}")
        print(f"sol_indices: {sol_indices}")
        print()

        print(f"row_offsets: {csr_row_offsets[i]}")
        print(f"sol_row_offsets: {sol_row_offsets}")
        print()

        if not torch.equal(torch.tensor(csr_values[i]), sol_values.cuda()):
            raise ValueError("values mismatch")

        if not torch.equal(torch.tensor(csr_indices[i]), sol_indices.cuda()):
            raise ValueError("indices mismatch")

        if not torch.equal(
            torch.tensor(csr_row_offsets[i], device="cuda"), sol_row_offsets.cuda()
        ):
            raise ValueError("row_offsets mismatch")

    print("Pass all cases")
