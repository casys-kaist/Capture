import torch
import pickle
import fire
import re
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _internal.pymemorial import TensorExporter, Colors, printwc

from tqdm import tqdm
from pprint import pprint
from dataclasses import dataclass, field

from vllm.model_executor.capture_metadata import CaptureMetadata
from vllm.attention.backends.xformers import XFormersMetadata

te = TensorExporter()
path_capture = "./results/validation/tensors/capture/"
path_vllm = "./results/validation/tensors/vllm/"

# Replace name with order for sorting
forward_order = {
    "input_tokens": 0,
    "attn_input": 1,
    # "qkv": 1.5,
    # "query": 2,
    # "key": 3,
    # "value": 4,
    "value_cache": 5,
    "attn_output": 6,
    "proj_output": 7,
    "output": 8,
}
forward_names = [k for k, v in sorted(forward_order.items(), key=lambda x: x[1])]


def load_tensor(path: str, name: str) -> torch.Tensor:
    tensor: torch.Tensor = te.load_only(path, name)
    return tensor


def get_capture_tensor_list():
    # Get all *.pkl files from the path. Note: .pkl extension is not included in the list.
    return TensorExporter().get_path_tensor_list(path_capture)


def get_vllm_tensor_list():
    return TensorExporter().get_path_tensor_list(path_vllm)


def extract_key(element):
    # Extract iter, layer, name using regular expression
    match = re.match(r"I(\d+)-L(\d+)-B(\d+)-(.+)", element)
    if match:
        iter_val = int(match.group(1))
        layer_val = int(match.group(2))
        mb_val = int(match.group(3))
        name_val = match.group(4)
        # (iter, layer, mb, order[name], name)
        return (iter_val, layer_val, mb_val, forward_order[name_val], name_val)
    else:
        # Return default value if no match
        return (float("inf"), float("inf"), float("inf"), None, element)


@dataclass
class CaptureTensorPart:
    iter: int
    layer: int
    mb: int
    name: str
    _tensor: torch.Tensor
    num_batches: int

    @staticmethod
    def load_tensor(path: str, name: str):
        tensor: torch.Tensor = load_tensor(path, name)
        iter, layer, mb, _, name = extract_key(name)
        return CaptureTensorPart(
            iter, layer, mb, name, tensor, num_batches=tensor.shape[0]
        )


@dataclass
class CaptureTensor:
    # TODO(shlee): Need to implement kvcache as well
    iter: int = None
    layer: int = None
    name: str = None
    _tensor: torch.Tensor = None
    mb_start_indices: list[int] = field(
        default_factory=list
    )  # If [0, 2, 6], then mb=0 starts at 0th, mb=1 at 2nd, mb=2 at 6th.

    @staticmethod
    def from_part(capture_tensor_part: CaptureTensorPart):
        capture_tensor = CaptureTensor()
        capture_tensor.iter = capture_tensor_part.iter
        capture_tensor.layer = capture_tensor_part.layer
        capture_tensor.name = capture_tensor_part.name
        capture_tensor._tensor = capture_tensor_part._tensor
        capture_tensor.mb_start_indices.append(0)
        return capture_tensor

    def append(self, capture_tensor: CaptureTensorPart):
        if self.iter is None:
            self.iter = capture_tensor.iter
            self.layer = capture_tensor.layer
            self.name = capture_tensor.name
            self._tensor = capture_tensor._tensor
            self.mb_start_indices.append(0)
            return
        else:
            assert (
                self.iter == capture_tensor.iter
                and self.layer == capture_tensor.layer
                and self.name == capture_tensor.name
            )

        self.mb_start_indices.append(self._tensor.shape[0])

        if self.name != "value_cache":
            print(
                f"[Concat] {self.name}: {self._tensor.shape} {capture_tensor._tensor.shape}"
            )
            self._tensor = torch.cat([self._tensor, capture_tensor._tensor], dim=0)
        else:
            # value_cache has shape [num_batches, max_block_len, block_size * hidden_size]
            # Need to pad with zeros if max_block_len changes

            def pad_tensor_to_max_block_len(
                tensor: torch.Tensor, target_block_len: int
            ):
                # tensor shape: [num_batches, block_len, block_size * hidden_size]
                num_batches, block_len, block_dim = tensor.shape
                if block_len < target_block_len:
                    pad_size = target_block_len - block_len
                    padding = torch.zeros(
                        (num_batches, pad_size, block_dim),
                        dtype=tensor.dtype,
                        device=tensor.device,
                    )
                    tensor = torch.cat([tensor, padding], dim=1)
                return tensor

            # For value_cache case
            self_max_block_len = self._tensor.shape[1]
            capture_max_block_len = capture_tensor._tensor.shape[1]
            max_block_len = max(self_max_block_len, capture_max_block_len)

            # Pad self._tensor and capture_tensor._tensor to max_block_len
            self._tensor = pad_tensor_to_max_block_len(self._tensor, max_block_len)
            capture_tensor._tensor = pad_tensor_to_max_block_len(
                capture_tensor._tensor, max_block_len
            )

            # Concatenate the padded tensors
            self._tensor = torch.cat([self._tensor, capture_tensor._tensor], dim=0)

    @property
    def shape(self):
        return self._tensor.shape


@dataclass
class CaptureTest:
    # (iter, layer) -> [CaptureTensor, ..., CaptureTensor] (len(forward_order) cp tensors)
    _capture_cases: dict[tuple[int, int], list[CaptureTensor]] = field(
        default_factory=dict
    )
    _vllm_cases: dict[tuple[int, int], list[CaptureTensor]] = field(
        default_factory=dict
    )
    num_prefill_micro_batches: int = 0
    num_decode_micro_batches: int = 0

    @staticmethod
    def create(
        sorted_capture_tensor_list: list[str], sorted_vllm_tensor_list: list[str]
    ):
        cp_test = CaptureTest()
        max_prefill_mb_id = 0
        max_decode_mb_id = 0
        for fname_capture_tensor in tqdm(sorted_capture_tensor_list):
            iter_id, layer_id, mb_id, order_id, name = extract_key(fname_capture_tensor)
            if (iter_id, layer_id) not in cp_test._capture_cases:
                cp_test._capture_cases[(iter_id, layer_id)] = [
                    None for _ in range(len(forward_order))
                ]
                cp_test._vllm_cases[(iter_id, layer_id)] = [
                    None for _ in range(len(forward_order))
                ]

            if iter_id == 0:
                max_prefill_mb_id = max(mb_id, max_prefill_mb_id)
            else:
                max_decode_mb_id = max(mb_id, max_decode_mb_id)

        cp_test.num_prefill_micro_batches = max_prefill_mb_id + 1
        cp_test.num_decode_micro_batches = max_decode_mb_id + 1
        return cp_test

    def load(self, iter_id: int, layer_id: int, order_id: int, name: str):
        def _load_tensor(is_capture: bool = False, mb_id=0):
            if is_capture:
                cases = self._capture_cases
                path = path_capture
            else:
                cases = self._vllm_cases
                path = path_vllm

            cp_tensor_part = CaptureTensorPart.load_tensor(
                path, f"I{iter_id}-L{layer_id}-B{mb_id}-{name}"
            )

            if cases[(iter_id, layer_id)][order_id] is None:
                # Tensor not yet loaded
                cases[(iter_id, layer_id)][order_id] = CaptureTensor.from_part(
                    cp_tensor_part
                )
            else:
                cases[(iter_id, layer_id)][order_id].append(cp_tensor_part)

        # Load capture tensors
        num_micro_batches = (
            self.num_prefill_micro_batches
            if iter_id == 0
            else self.num_decode_micro_batches
        )
        for mb_id in range(num_micro_batches):
            _load_tensor(is_capture=True, mb_id=mb_id)
            _load_tensor(is_capture=False, mb_id=mb_id)

        # Load vllm tensors
        # _load_tensor(is_capture=False, mb_id=0)

    def do_test(self, name_filter: str = None, verbose=False, skip_prefill=False):
        for iter_id, layer_id in self._capture_cases.keys():
            if skip_prefill and iter_id == 0:
                continue

            for order_id in range(len(forward_order)):
                if iter_id == 0 and forward_names[order_id] in [
                    "qkv",
                    "query",
                    "key",
                    "value",
                    "value_cache",
                ]:
                    # Don't compare value_cache in prefill
                    continue

                if layer_id > 0 and forward_names[order_id] == "input_tokens":
                    # Don't compare input_tokens from the second layer onwards
                    continue

                # TODO(shlee): Need to fix hardcoded layer id constant
                if (layer_id != 32 and forward_names[order_id] == "output") or (
                    layer_id == 32 and forward_names[order_id] != "output"
                ):
                    # Only compare output at layer 32
                    continue

                if (name_filter is not None) and (
                    name_filter not in forward_names[order_id]
                ):
                    continue

                self.load(iter_id, layer_id, order_id, forward_names[order_id])

                cp_tensor = self._capture_cases[(iter_id, layer_id)][order_id]
                vllm_tensor = self._vllm_cases[(iter_id, layer_id)][order_id]

                if cp_tensor is None and vllm_tensor is None:
                    # Name-filtered tensor
                    continue

                assert cp_tensor.iter == vllm_tensor.iter
                assert cp_tensor.layer == vllm_tensor.layer
                assert cp_tensor.name == vllm_tensor.name

                if not (
                    succ := compare(
                        iter_id,
                        layer_id,
                        cp_tensor.name,
                        cp_tensor,
                        vllm_tensor,
                        verbose,
                    )
                ):
                    print(
                        f"[FAIL] iter: {iter_id}, layer: {layer_id}, op: {forward_names[order_id]}"
                    )
                    sample_idx = 1
                    if name_filter is not None:
                        sample_idx = forward_order[name_filter]
                    if self._capture_cases[(iter_id, 0)][sample_idx] is not None:
                        print(
                            f"mb_start_indices: {self._capture_cases[(iter_id, 0)][sample_idx].mb_start_indices}"
                        )  # Get mb_start_indices from attn_input
                    return


def compare(
    iter_id: int,
    layer_id: int,
    name: str,
    cp_tensor: CaptureTensor,
    vl_tensor: CaptureTensor,
    verbose=False,
):
    # print(f"Capture: {tensor_capture.shape}")
    # print(f"vllm: {tensor_vllm.shape}")

    # if len(tensor_capture.shape) == 2:
    #     # [1, 37, 4096] -> [37, 4096]
    #     tensor_capture = tensor_capture.squeeze(0)
    # if len(tensor_vllm.shape) != 2:
    #     tensor_vllm = tensor_vllm.squeeze(0)

    assert (
        cp_tensor.shape == vl_tensor.shape
    ), f"{name}: {cp_tensor.shape} != {vl_tensor.shape}"

    is_equal = torch.equal(cp_tensor._tensor, vl_tensor._tensor)
    # is_equal = torch.allclose(cp_tensor._tensor, vl_tensor._tensor, atol=1e-2)
    if is_equal:
        printwc(Colors.GREEN, f"I{iter_id}-L{layer_id}-{name} {cp_tensor.shape} [PASS]")
        return True
    else:
        printwc(Colors.RED, f"I{iter_id}-L{layer_id}-{name} {cp_tensor.shape} [FAIL]")
        print_fail_info(cp_tensor, cp_tensor._tensor, vl_tensor._tensor, verbose)
        return False


def print_fail_info(
    cp_tensor: CaptureTensor,
    tensor_capture: torch.Tensor,
    tensor_vllm: torch.Tensor,
    verbose: bool,
):
    name = cp_tensor.name
    printwc(f"{name} [FAIL]")
    printwc(f"Capture: {tensor_capture}")
    printwc(f"vllm: {tensor_vllm}")

    # Total number of elements
    total_elements = tensor_capture.numel()
    print(f"Total elements: {total_elements}")

    if name == "value_cache":
        # value_cache has shape [num_batches, max_block_len, block_size * hidden_size]
        block_size = 16
        num_batches, max_block_len, block_dim = tensor_capture.shape
        tensor_capture = tensor_capture.view(
            num_batches, max_block_len, block_size, block_dim // block_size
        )
        tensor_vllm = tensor_vllm.view(
            num_batches, max_block_len, block_size, block_dim // block_size
        )

    # Number of different elements
    difference = tensor_capture != tensor_vllm
    num_different_elements = torch.sum(difference).item()
    print(f"Different elements: {num_different_elements}")

    # Calculate percentage
    percent_different = (num_different_elements / total_elements) * 100
    print(f"Different element percentage: {percent_different:.2f}%")

    # Find [num_tokens] dimension with different elements
    if name == "value_cache":
        diff_indices = torch.nonzero(difference, as_tuple=True)
        diff_batch = diff_indices[0].unique()
        diff_block_idx = diff_indices[1].unique()
        diff_token_idx = diff_indices[2].unique()
        diff_hidden_idx = diff_indices[3].unique()
        if verbose:
            # print("Dimensions [batch, block_idx] with different elements:")
            # for b in diff_batch:
            #     for i in diff_block_idx:
            #         if torch.any(difference[b, i]):
            #             print(f"[{b.item()}][{i.item()}]")

            print("Dimensions [batch, block_idx, token_idx] with different elements:")
            for b in diff_batch:
                for i in diff_block_idx:
                    for t in diff_token_idx:
                        if torch.any(difference[b, i, t]):
                            print(f"[{b.item()}][{i.item()}][{t.item()}]")
                            diff = tensor_capture[b][i][t] - tensor_vllm[b][i][t]
                            print(f"capture: {tensor_capture[b][i][t]}")
                            print(f"vllm: {tensor_vllm[b][i][t]}")
                            print(f"diff: {diff}")
                            print(diff[diff.nonzero()])

        print(f"tensor_capture: {tensor_capture.shape}")
        print(f"tensor_vllm: {tensor_vllm.shape}")
        print()

    elif name == "input_tokens":
        # input_tokens
        # prefill: [num_tokens]
        # decode: [num_batches]
        diff_indices = torch.nonzero(difference, as_tuple=True)
        diff_batch = diff_indices[0].unique()
        if verbose:
            print("Dimensions [batch] with different elements:")
            for b in diff_batch:
                if torch.any(difference[b]):
                    print(f"[{b.item()}]")
            print()

    else:
        # hidden_states
        num_tokens, _ = tensor_capture.shape
        diff_indices = torch.nonzero(difference, as_tuple=True)
        diff_num_tokens = diff_indices[0].unique()
        diff_hidden_idx = diff_indices[1].unique()

        if verbose:
            print("Dimensions [num_tokens] with different elements:")
            for n in diff_num_tokens:
                if torch.any(difference[n]):
                    print(f"[{n.item()}]")
            print(f"Capture: {tensor_capture[n]}")
            print(f"vllm: {tensor_vllm[n]}")
            diff = tensor_capture[n] - tensor_vllm[n]
            print(f"diff: {tensor_capture[n] - tensor_vllm[n]}")

            # print("Dimensions [num_tokens, hidden_states] with different elements:")
            # for b in diff_num_tokens:
            #     for i in diff_hidden_idx:
            #         if torch.any(difference[b, i]):
            #             print(f"[{b.item()}][{i.item()}]")
            #         diff = tensor_capture[b] - tensor_vllm[b]
            #         print(f"diff: {diff}")
            #         print(diff[diff.nonzero()])

            print()


def sort_path_tensor_list(tensor_list):
    # Sort the list using sort key
    sorted_list = sorted(tensor_list, key=extract_key)
    return sorted_list


def main(
    list: bool = False,
    test: bool = False,
    name: str = None,
    verbose: bool = False,
    skip_prefill=False,
):
    capture_tensor_list = get_capture_tensor_list()
    vllm_tensor_list = get_vllm_tensor_list()
    exclude_list = ["attn_metadata", "capture_metadata"]
    capture_tensor_list = [
        x
        for x in capture_tensor_list
        if not any(exclude in x for exclude in exclude_list)
    ]
    vllm_tensor_list = [
        x for x in vllm_tensor_list if not any(exclude in x for exclude in exclude_list)
    ]
    capture_tensor_list: list[str] = sort_path_tensor_list(capture_tensor_list)
    vllm_tensor_list: list[str] = sort_path_tensor_list(vllm_tensor_list)

    if list:
        # Print the saved tensor list
        pprint(capture_tensor_list)

    if test:
        # Name filtering
        # if name is not None:
        #     capture_tensor_list = [x for x in capture_tensor_list if name in x]
        #     vllm_tensor_list = [x for x in vllm_tensor_list if name in x]

        cp_test = CaptureTest.create(capture_tensor_list, vllm_tensor_list)
        cp_test.do_test(name, verbose=verbose, skip_prefill=skip_prefill)

        # for name in tensor_list:
        #     if not (succ := compare(name, verbose)):
        #         break


if __name__ == "__main__":
    fire.Fire(main)

    # Summary:
    # 1) Load tensor_part from each path
    # 2) Merge each micro batch tensor_part into capture_tensor
    # 3) Put all of these into CaptureTest and run do_test()

    # cm0: CaptureMetadata = load_tensor(path_capture, "I0-L0-capture_metadata")
    # am0: XFormersMetadata = load_tensor(path_vllm, "I0-L0-attn_metadata")

    # cm1: CaptureMetadata = load_tensor(path_capture, "I1-L0-capture_metadata")
    # am1: XFormersMetadata = load_tensor(path_vllm, "I1-L0-attn_metadata")

    # pprint(cm0.gpu_kv_slot_mapping)
    # pprint(am0.slot_mapping)

    # pprint(cm1.gpu_kv_slot_mapping)
    # pprint(am1.slot_mapping)
