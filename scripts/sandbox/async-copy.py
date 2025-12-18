import torch
import fire
from dataclasses import dataclass
from typing import Optional

from vllm.timer import *


@dataclass
class CacheEngine:
    num_blocks: int
    block_size: int
    hidden_size: int

    def create_cache(self) -> torch.Tensor:
        return torch.zeros(
            (self.num_blocks, self.block_size, self.hidden_size),
            dtype=torch.float16,
            device="cpu",
            pin_memory=True,
        )

    def create_buffer(self) -> torch.Tensor:
        return torch.zeros(
            (self.num_blocks, self.block_size, self.hidden_size),
            dtype=torch.float16,
            device="cuda",
        )


def copy_cache_to_buffer(
    cache: torch.Tensor, buffer: torch.Tensor, transfer_unit: Optional[int] = None
):
    with VCudaTimer(flag_breakdown=True) as t:
        if transfer_unit is None:
            buffer.copy_(cache, non_blocking=True)
            print(
                f"unit size: {buffer.numel() * buffer.element_size() / 1024 / 1024:.2f} MB"
            )
        else:
            num_blocks = cache.size(0)
            print(
                f"unit size: {buffer[:transfer_unit].numel() * buffer.element_size() / 1024 / 1024:.2f} MB"
            )
            for i in range(0, num_blocks, transfer_unit):
                buffer[i : i + transfer_unit].copy_(
                    cache[i : i + transfer_unit], non_blocking=True
                )
    return t


def main(num_blocks: int, block_size: int, hidden_size: int, transfer_unit: int = None):
    ce = CacheEngine(num_blocks, block_size, hidden_size)
    act_cache = ce.create_cache()
    act_buf = ce.create_buffer()

    print(f"buf size: {act_buf.element_size() * act_buf.numel() / 1024 / 1024:,} MB")

    timer = copy_cache_to_buffer(act_cache, act_buf, transfer_unit=transfer_unit)

    print(f"Elapsed time: {timer.to_ms():,} ms")
    print(
        f"effective bandwidth: {act_buf.element_size() * act_buf.numel() / timer.to_sec(float) / 1024 / 1024 / 1024:,.2f} GB/s"
    )


if __name__ == "__main__":
    fire.Fire(main)
