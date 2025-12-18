from typing import Union
import torch

# Example tensors A and B
A = torch.tensor(
    [
        [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        [
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        [
            31,
            32,
            33,
            34,
            35,
            36,
            37,
            38,
            39,
            40,
            41,
            42,
            43,
            44,
            45,
            46,
            47,
            48,
            49,
            50,
            51,
            52,
            53,
            54,
            55,
            56,
            57,
            58,
            59,
            60,
        ],
    ],
    dtype=torch.float32,
    device="cuda",
)

B = torch.zeros((10, 40), dtype=torch.float32, device="cuda")  # Set B size appropriately

# Number of elements to copy and start position for each row
slice_sizes = torch.tensor([10, 20, 30], device="cuda")
start_indices_B = torch.tensor([1, 2, 3], device="cuda")
row_indices_B = torch.tensor([4, 6, 8], device="cuda")

# Generate row indices
row_indices = torch.arange(A.size(0), device="cuda").repeat_interleave(slice_sizes)

# Generate column indices
col_indices_A = torch.cat([torch.arange(size, device="cuda") for size in slice_sizes])
col_indices_B = torch.cat(
    [
        torch.arange(start, start + size, device="cuda")
        for start, size in zip(start_indices_B, slice_sizes)
    ]
)

# Copy selected values to appropriate positions in B
B[row_indices_B.repeat_interleave(slice_sizes), col_indices_B] = A[
    row_indices, col_indices_A
]

print("A:", A)
print("B:", B)


def dynamic_slice_copy(
    dst: Union[torch.Tensor, list[torch.Tensor]],
    src: Union[torch.Tensor, list[torch.Tensor]],
    dst_row_indices: torch.Tensor,
    dst_col_start_indices: torch.Tensor,
    sizes: torch.Tensor,
):
    """
    Performs: B[[d0, d1, ...], [s0:s0+k0, s1:s1+k1, ...]] = A[:, [:k0, :k1, ...]]
    """

    if isinstance(dst, list):
        assert isinstance(src, list)
        assert len(dst) == len(src)
        dst_sample = dst[0]
        src_sample = src[0]
    else:
        dst_sample = dst
        src_sample = src

    assert (
        dst_sample.ndim == 2
        and src_sample.ndim == 2
        and dst_col_start_indices.ndim == 1
        and sizes.ndim == 1
    )
    assert dst_col_start_indices.size(0) == sizes.size(0)

    # for i in range(start_indices.size(0)):
    #     dst[:, start_indices[i] : start_indices[i] + sizes[i]].copy_(src[:, : sizes[i]])

    max_len = sizes.max().item()

    row_indices_src = torch.arange(
        src_sample.size(0), device=src_sample.device
    ).repeat_interleave(sizes)
    row_indices_dst = dst_row_indices.repeat_interleave(sizes)

    col_indices_src = torch.cat(
        [torch.arange(size, device=src_sample.device) for size in sizes]
    )
    col_indices_dst = torch.cat(
        [
            torch.arange(start, start + size, device=src_sample.device)
            for start, size in zip(dst_col_start_indices, sizes)
        ]
    )

    if isinstance(dst, list):
        for i in range(len(dst)):
            dst[row_indices_dst, col_indices_dst] = src[
                row_indices_src, col_indices_src
            ]
    else:
        dst[row_indices_dst, col_indices_dst] = src[row_indices_src, col_indices_src]


B = torch.zeros((10, 40), dtype=torch.float32, device="cuda")  # Set B size appropriately

dynamic_slice_copy(B, A, row_indices_B, start_indices_B, slice_sizes)

print("B:", B)
