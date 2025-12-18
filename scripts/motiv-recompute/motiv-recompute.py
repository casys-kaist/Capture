import os
import sys


def set_module_root_dir(cnt_up: int):
    # Specify how many levels up from current source code to set as root directory.
    # For example: /home/memorial/PRsim/src/sandbox/spm-potential/main.py
    # To add PRsim/src as root dir in main.py
    # Call set_module_root_dir(2).
    path = os.path.abspath(os.path.dirname(__file__))
    for i in range(cnt_up):
        path = os.path.dirname(path)
    sys.path.append(path)


set_module_root_dir(1)

from capture_runner import *
from fire import Fire

# Initialize all flags to False
enable_capture = False
flag_profile = False
flag_turn_on_icache = False
flag_async_load_merging: bool = False
flag_mixed_attn_cache: bool = False
flag_overlap = False
flag_all_weight_on_host = False
flag_init_weight_on_gpu = False
flag_info = False
flag_no_gpu_cache = False
flag_print_prompt = False
flag_print_output = False
flag_validation = False
flag_tensor_save = False

num_host_kv_blocks = 0
num_host_act_blocks = 0
max_batch_size = None
max_num_recompute_tokens = None
host_mem_size_GB = None
flag_mixed_attn_cache = False
flag_allocate_by_balance = False

max_num_load_act_tokens = 0
max_num_load_kv_tokens = 0
max_num_store_act_tokens = 0
max_num_store_kv_tokens = 0

prompt_len = 0  # No meaning in gen_mode="variable"
gen_len: int = 0  # No meaning in gen_mode="variable"

####################################
####################################

exp_name: str = "vllm"
model: str = "opt-30b"
dataset: str = "dummy"
# dataset: str = "sharegpt"
gen_mode: str = "fixed"
# gen_mode: str = "variable"

prompt_len = 512
gen_len = 2


num_prompts: int = 2048
seed = 0
gpu_memory_utilization: float = 0.7
kvc_ratio: float = 0.0

max_num_micro_batches = 64
max_batch_size = None
# max_num_recompute_tokens = 4096

max_num_store_act_tokens = 0  # prefill
max_num_store_kv_tokens = 8192
max_num_load_act_tokens = 0  # rt
max_num_load_kv_tokens = 53000
# 30b is 70000
# 66b is 53000 (50176)

num_host_kv_blocks = 0
num_host_act_blocks = 0
host_mem_size_GB = 128
flag_mixed_attn_cache = False
flag_allocate_by_balance = False  # Must be used together with mixed attn
flag_batching_by_balance = False

max_num_requests = 2048
max_num_mb_requests = 2048

enable_capture: bool = True
flag_profile = False
flag_turn_on_icache = False
flag_async_load_merging: bool = True
flag_overlap = True
flag_all_weight_on_host = False

flag_info = True
flag_no_gpu_cache = False

# flag_print_prompt = True
# flag_print_output = True

# flag_validation = True
# flag_tensor_save = True


def main(
    exp_name: str,
    model: str,
    num_prompts: int,
    prompt_len: str,
    gen_len: str,
    host_mem_size_GB: int,
    max_num_recompute_tokens: int,
):
    # In this experiment num_prompts = max_batch_size
    run_capture(
        path_result=f"/mnt/codes/capture.code/capture/scripts/motiv-recompute/res/{exp_name}-{model},n{num_prompts},l{prompt_len},g{gen_len},{host_mem_size_GB}GB,r{max_num_recompute_tokens}.txt",
        exp_name=exp_name,
        model=model,
        dataset=dataset,
        gen_mode=gen_mode,
        num_prompts=num_prompts,
        prompt_len=prompt_len,  # No meaning in gen_mode="variable"
        gen_len=gen_len,  # No meaning in gen_mode="variable"
        seed=seed,
        enable_capture=enable_capture,
        flag_turn_on_icache=flag_turn_on_icache,
        flag_async_load_merging=flag_async_load_merging,
        flag_mixed_attn_cache=flag_mixed_attn_cache,
        flag_allocate_by_balance=flag_allocate_by_balance,
        flag_batching_by_balance=flag_batching_by_balance,
        kvc_ratio=kvc_ratio,
        gpu_memory_utilization=gpu_memory_utilization,
        max_batch_size=num_prompts,
        max_num_micro_batches=max_num_micro_batches,
        max_num_recompute_tokens=max_num_recompute_tokens,
        max_num_load_act_tokens=max_num_load_act_tokens,
        max_num_load_kv_tokens=max_num_load_kv_tokens,
        max_num_store_act_tokens=max_num_store_act_tokens,
        max_num_store_kv_tokens=max_num_store_kv_tokens,
        num_host_kv_blocks=num_host_kv_blocks,
        num_host_act_blocks=num_host_act_blocks,
        host_mem_size_GB=host_mem_size_GB,
        max_num_requests=num_prompts,
        max_num_mb_requests=num_prompts,
        flag_profile=flag_profile,
        flag_info=flag_info,
        flag_tensor_save=flag_tensor_save,
        flag_validation=flag_validation,
        flag_overlap=flag_overlap,
        flag_all_weight_on_host=flag_all_weight_on_host,
        flag_no_gpu_cache=flag_no_gpu_cache,
        flag_print_prompt=flag_print_prompt,
        flag_print_output=flag_print_output,
    )


if __name__ == "__main__":
    Fire(main)
