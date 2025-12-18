from dataclasses import dataclass
import torch
import gc

from vllm.types import *
from vllm.utils import *


@dataclass
class HeteroModelWeight:
    name: str = None
    layer_id: int = None
    type: HeteroTensorType = None

    # WGT_GPU, WGT_CPU use only _tensor
    # WGT_MIXED: _tensor on host, _gpu_tensor on GPU
    _tensor: torch.Tensor = None
    _gpu_tensor: torch.Tensor = None
    num_gpu_rows: int = 0  # Set to 0 if not WGT_MIXED
    param: torch.nn.Parameter = None

    _load_ranges: list[tuple[int, int]] = (
        None  # mb_idx -> (start, end). Use end directly without +1.
    )

    def __post_init__(self):
        if self.type in [HeteroTensorType.WGT_CPU, HeteroTensorType.WGT_MIXED]:
            # MIXED: Load everything as WGT_CPU first, then keep only some on host later
            self._tensor = self._tensor.pin_memory()

    @property
    def tensor(self):
        return self._tensor

    @property
    def gpu_tensor(self):
        return self._gpu_tensor

    def set_load_ranges(
        self, num_micro_batches: int, recomp_tokens_ratios: list[float]
    ):
        wgt_size = self._tensor.shape[0]
        wgt_allocation: list[int] = []
        self._load_ranges: list[tuple[int, int]] = []
        for ratio in recomp_tokens_ratios:
            allocation = int(ratio * wgt_size)
            wgt_allocation.append(allocation)

        # Adjust the remaining wgt_size due to rounding errors
        distributed_wgt = sum(wgt_allocation)
        remaining_wgt = wgt_size - distributed_wgt

        n = len(wgt_allocation)
        for i in range(remaining_wgt):
            wgt_allocation[i % n] += 1

        offset = 0
        for i in range(num_micro_batches):
            start = offset
            end = offset + wgt_allocation[i]
            self._load_ranges.append((start, end))
            offset = end

    def copy_from(
        self,
        src: "HeteroModelWeight",
        stream: torch.cuda.Stream = None,
        num_micro_batches: int = 1,
        curr_micro_batch=0,
        non_blocking: bool = True,
        profile_step_rate: float = None,
    ):
        if stream is None:
            stream = torch.cuda.default_stream()

        assert self._tensor is not None

        num_gpu_rows = src.num_gpu_rows

        with torch.cuda.stream(stream):
            nvtx_push_range(f"L{src.layer_id}-B{curr_micro_batch}-{self.name} load")

            # Profile mode
            if profile_step_rate is not None:
                profile_step_size = int(self._tensor.shape[0] * profile_step_rate)
                self._tensor[:profile_step_size].copy_(
                    src._tensor[:profile_step_size],
                    non_blocking=non_blocking,
                )

            else:
                # In copy_from, self is wgt_buf, so use other (weight) for step_size
                step_size = src._tensor.shape[0] // num_micro_batches
                src_start = step_size * curr_micro_batch
                dst_start = num_gpu_rows + src_start
                if curr_micro_batch == num_micro_batches - 1:
                    src_end = src._tensor.shape[0]
                    dst_end = self._tensor.shape[0]
                else:
                    src_end = step_size * (curr_micro_batch + 1)
                    dst_end = num_gpu_rows + src_end

                self._tensor[dst_start:dst_end].copy_(
                    src._tensor[src_start:src_end],
                    non_blocking=non_blocking,
                )

                if num_gpu_rows > 0:
                    self._tensor[:num_gpu_rows].copy_(
                        src._gpu_tensor[:num_gpu_rows], non_blocking=non_blocking
                    )

            # else:
            #     # Not implemented
            #     start, end = self._load_ranges[curr_micro_batch]
            #     self._tensor[start:end].copy_(
            #         src._tensor[start:end], non_blocking=non_blocking
            #     )
            #     print(
            #         f"[mb={curr_micro_batch}] {self.name} loaded from {start} to {end}"
            #     )

            nvtx_pop_range()

    def set_gpu_wgt_ratio(self, gpu_wgt_ratio: float):
        if self.type != HeteroTensorType.WGT_MIXED:
            raise ValueError("Only WGT_MIXED can have num_gpu_rows")

        ori_wgt_rows = self._tensor.shape[0]
        self.gpu_wgt_ratio = gpu_wgt_ratio
        self.num_gpu_rows = int(ori_wgt_rows * gpu_wgt_ratio)
        self._gpu_tensor = self._tensor[: self.num_gpu_rows].to("cuda")
        self._tensor = self._tensor[self.num_gpu_rows :].pin_memory()

        # del self.param
        # gc.collect()

        if self.layer_id == 0:
            ctrl = KVControl()
            ctrl.info(
                f"({self.name}) num_gpu_rows: {self.num_gpu_rows:,} / {ori_wgt_rows:,}"
            )


@dataclass
class HeteroModelLayer:
    w_qkv: HeteroModelWeight = None
    b_qkv: HeteroModelWeight = None

    w_o: HeteroModelWeight = None
    b_o: HeteroModelWeight = None

    w_gate_up: HeteroModelWeight = None
    b_gate_up: HeteroModelWeight = None

    w_down: HeteroModelWeight = None
    b_down: HeteroModelWeight = None

    @staticmethod
    def create_buffer(
        layer_sample: "HeteroModelLayer",
    ):
        w_qkv = HeteroModelWeight(
            "w_qkv",
            -1,
            HeteroTensorType.WGT_GPU,
            torch.empty_like(layer_sample.w_qkv.tensor, device="cuda"),
        )
        b_qkv = HeteroModelWeight(
            "b_qkv",
            -1,
            HeteroTensorType.WGT_GPU,
            torch.empty_like(layer_sample.b_qkv.tensor, device="cuda"),
        )

        w_o = HeteroModelWeight(
            "w_o",
            -1,
            HeteroTensorType.WGT_GPU,
            torch.empty_like(layer_sample.w_o.tensor, device="cuda"),
        )
        b_o = HeteroModelWeight(
            "b_o",
            -1,
            HeteroTensorType.WGT_GPU,
            torch.empty_like(layer_sample.b_o.tensor, device="cuda"),
        )

        w_gate_up = HeteroModelWeight(
            "w_gate_up",
            -1,
            HeteroTensorType.WGT_GPU,
            torch.empty_like(layer_sample.w_gate_up.tensor, device="cuda"),
        )
        b_gate_up = HeteroModelWeight(
            "b_gate_up",
            -1,
            HeteroTensorType.WGT_GPU,
            torch.empty_like(layer_sample.b_gate_up.tensor, device="cuda"),
        )

        w_down = HeteroModelWeight(
            "w_down",
            -1,
            HeteroTensorType.WGT_GPU,
            torch.empty_like(layer_sample.w_down.tensor, device="cuda"),
        )
        b_down = HeteroModelWeight(
            "b_down",
            -1,
            HeteroTensorType.WGT_GPU,
            torch.empty_like(layer_sample.b_down.tensor, device="cuda"),
        )

        return HeteroModelLayer(
            w_qkv=w_qkv,
            b_qkv=b_qkv,
            w_o=w_o,
            b_o=b_o,
            w_gate_up=w_gate_up,
            b_gate_up=b_gate_up,
            w_down=w_down,
            b_down=b_down,
        )

    def copy_from(
        self,
        other: "HeteroModelLayer",
        stream: torch.cuda.Stream = None,
        num_micro_batches: int = 1,
        curr_micro_batch=0,
        event_wgt_qkv_loaded: torch.cuda.Event = None,
        event_wgt_loaded: torch.cuda.Event = None,
        profile_step_rate: float = None,
    ):
        self.w_qkv.copy_from(
            other.w_qkv,
            stream=stream,
            num_micro_batches=num_micro_batches,
            curr_micro_batch=curr_micro_batch,
            profile_step_rate=profile_step_rate,
        )
        if self.b_qkv is not None:
            self.b_qkv.copy_from(
                other.b_qkv,
                stream=stream,
                num_micro_batches=num_micro_batches,
                curr_micro_batch=curr_micro_batch,
                profile_step_rate=profile_step_rate,
            )

        if event_wgt_qkv_loaded is not None:
            event_wgt_qkv_loaded.record(stream)

        self.w_o.copy_from(
            other.w_o,
            stream=stream,
            num_micro_batches=num_micro_batches,
            curr_micro_batch=curr_micro_batch,
            profile_step_rate=profile_step_rate,
        )
        if self.b_o is not None:
            self.b_o.copy_from(
                other.b_o,
                stream=stream,
                num_micro_batches=num_micro_batches,
                curr_micro_batch=curr_micro_batch,
                profile_step_rate=profile_step_rate,
            )

        self.w_gate_up.copy_from(
            other.w_gate_up,
            stream=stream,
            num_micro_batches=num_micro_batches,
            curr_micro_batch=curr_micro_batch,
            profile_step_rate=profile_step_rate,
        )
        if self.b_gate_up is not None:
            self.b_gate_up.copy_from(
                other.b_gate_up,
                stream=stream,
                num_micro_batches=num_micro_batches,
                curr_micro_batch=curr_micro_batch,
                profile_step_rate=profile_step_rate,
            )

        self.w_down.copy_from(
            other.w_down,
            stream=stream,
            num_micro_batches=num_micro_batches,
            curr_micro_batch=curr_micro_batch,
            profile_step_rate=profile_step_rate,
        )
        if self.b_down is not None:
            self.b_down.copy_from(
                other.b_down,
                stream=stream,
                num_micro_batches=num_micro_batches,
                curr_micro_batch=curr_micro_batch,
                profile_step_rate=profile_step_rate,
            )

        # TODO: Implement event record

        # if (curr_micro_batch == num_micro_batches - 1) and (
        #     event_wgt_loaded is not None
        # ):
        if event_wgt_loaded is not None:
            event_wgt_loaded.record(stream)

    def set_load_ranges(
        self, num_micro_batches: int, recomp_tokens_ratios: list[float]
    ):
        self.w_qkv.set_load_ranges(num_micro_batches, recomp_tokens_ratios)
        if self.b_qkv is not None:
            self.b_qkv.set_load_ranges(num_micro_batches, recomp_tokens_ratios)

        self.w_o.set_load_ranges(num_micro_batches, recomp_tokens_ratios)
        if self.b_o is not None:
            self.b_o.set_load_ranges(num_micro_batches, recomp_tokens_ratios)

        self.w_gate_up.set_load_ranges(num_micro_batches, recomp_tokens_ratios)
        if self.b_gate_up is not None:
            self.b_gate_up.set_load_ranges(num_micro_batches, recomp_tokens_ratios)

        self.w_down.set_load_ranges(num_micro_batches, recomp_tokens_ratios)
        if self.b_down is not None:
            self.b_down.set_load_ranges(num_micro_batches, recomp_tokens_ratios)

    def get_gpu_wgt_size(self, dtype_bytes):
        # This function must only be called after hct.set_gpu_wgt_ratio().
        # Before that, hetero weight's gpu_tensor is None.
        assert self.w_qkv.gpu_tensor is not None
        size_gpu_tensor = (
            self.w_qkv.gpu_tensor.numel()
            + self.b_qkv.gpu_tensor.numel()
            + self.w_o.gpu_tensor.numel()
            + self.b_o.gpu_tensor.numel()
            + self.w_gate_up.gpu_tensor.numel()
            + self.b_gate_up.gpu_tensor.numel()
            + self.w_down.gpu_tensor.numel()
            + self.b_down.gpu_tensor.numel()
        ) * dtype_bytes

        return size_gpu_tensor

    def get_layer_size_bytes(self, dtype_bytes):
        # Use only before moving weights to GPU in WGT_MIXED.
        # This function returns size of tensor excluding gpu_tensor.
        size_tensor = (
            self.w_qkv.tensor.numel()
            + self.b_qkv.tensor.numel()
            + self.w_o.tensor.numel()
            + self.b_o.tensor.numel()
            + self.w_gate_up.tensor.numel()
            + self.b_gate_up.tensor.numel()
            + self.w_down.tensor.numel()
            + self.b_down.tensor.numel()
        ) * dtype_bytes

        return size_tensor

    def set_gpu_wgt_ratio(self, gpu_wgt_ratio: float):
        self.w_qkv.set_gpu_wgt_ratio(gpu_wgt_ratio)
        if self.b_qkv is not None:
            self.b_qkv.set_gpu_wgt_ratio(gpu_wgt_ratio)

        self.w_o.set_gpu_wgt_ratio(gpu_wgt_ratio)
        if self.b_o is not None:
            self.b_o.set_gpu_wgt_ratio(gpu_wgt_ratio)

        self.w_gate_up.set_gpu_wgt_ratio(gpu_wgt_ratio)
        if self.b_gate_up is not None:
            self.b_gate_up.set_gpu_wgt_ratio(gpu_wgt_ratio)

        self.w_down.set_gpu_wgt_ratio(gpu_wgt_ratio)
        if self.b_down is not None:
            self.b_down.set_gpu_wgt_ratio(gpu_wgt_ratio)
