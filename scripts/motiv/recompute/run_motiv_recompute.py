from vllm import LLM, SamplingParams, KVControl, IterationLog
from fire import Fire

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from _internal.pymemorial import MStat, Colors, printwc, MTimer as Timer

import random
import torch
import numpy as np
import time


def get_test_inputs(prompt_len: int, num_prompts: int, tokenizer):
    prompts = ["Paris is the capital city of"]
    input_ids = tokenizer(
        prompts,
        padding="max_length",
        max_length=prompt_len,
    ).input_ids
    return (input_ids[0],) * num_prompts


def main(
    model: str = "opt-6.7b",
    num_prompts: int = 1,
    prompt_len: int = 1,
    gen_len: int = 2,
    seed=None,
    enable_capture: bool = False,
    flag_turn_on_icache: bool = False,
    kvc_ratio: float = 1.0,
    gpu_memory_utilization: float = 0.9,
    max_paddings: int = 1000000,
    max_batch_size: int = None,
    max_num_batched_tokens: int = 4096,
    max_num_prefill_tokens: int = 4096,
    max_num_load_tokens: int = 4096,
    max_num_micro_batches: int = 1,
    max_num_recompute_tokens: int = None,
    num_ensured_empty_blocks: int = 0,
    num_host_kv_blocks: int = 0,
    num_host_act_blocks: int = 0,
    large_block_size: int = 0,
    flag_compression: bool = False,
    max_num_requests: int = 0,
    max_num_mb_requests: int = 0,
    sp_cache_block_size: int = 0,
    num_gpu_sp_blocks: int = 0,
    num_host_sp_blocks: int = 0,
    num_comp_exp_bits: int = 0,
    density: float = 0.0,
    flag_profile: bool = False,
    flag_info: bool = False,
    flag_tensor_save: bool = False,
    flag_validation: bool = False,
    flag_overlap: bool = False,
    flag_all_weight_on_host: bool = False,
    flag_breakdown: bool = False,
    flag_no_gpu_cache: bool = False,
    flag_print_prompt: bool = False,
    flag_print_output: bool = False,
    mb_sizes: str = None,
):
    if seed is None:
        seed = int(time.time())

    match model:
        case "llama-7b":
            model_name = "llama-7b"
            model_path = "meta-llama/Llama-2-7b-hf"
        case "llama-13b":
            model_name = "llama-13b"
            model_path = "meta-llama/Llama-2-13b-hf"
        case "llama-33b":
            model_name = "llama-33b"
            model_path = "meta-llama/llama-33b-hf"
        case "llama-65b":
            model_name = "llama-65b"
            model_path = "meta-llama/llama-65b-hf"
        case "opt-125m":
            model_name = "opt-125m"
            model_path = "facebook/opt-125m"
        case "opt-6.7b":
            model_name = "opt-6.7b"
            model_path = "facebook/opt-6.7b"
        case "opt-13b":
            model_name = "opt-13b"
            model_path = "facebook/opt-13b"
        case "opt-30b":
            model_name = "opt-30b"
            model_path = "facebook/opt-30b"
        case "opt-66b":
            model_name = "opt-66b"
            model_path = "facebook/opt-66b"

    # TODO(shlee): Add logic to allocate the number of host blocks based on memory GB input
    llm = LLM(
        model=model_path,
        model_name=model_name,
        seed=seed,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_capture=enable_capture,
        max_batch_size=max_batch_size,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_prefill_tokens=max_num_prefill_tokens,
        max_num_load_tokens=max_num_load_tokens,
        max_num_micro_batches=max_num_micro_batches,
        max_num_recompute_tokens=max_num_recompute_tokens,
        max_paddings=max_paddings,
        num_ensured_empty_blocks=num_ensured_empty_blocks,
        flag_turn_on_icache=flag_turn_on_icache,
        kvc_ratio=kvc_ratio,
        num_host_kv_blocks=num_host_kv_blocks,
        num_host_act_blocks=num_host_act_blocks,
        large_block_size=large_block_size,
        flag_compression=flag_compression,
        max_num_requests=max_num_requests,
        max_num_mb_requests=max_num_mb_requests,
        sp_cache_block_size=sp_cache_block_size,
        num_host_sp_blocks=num_host_sp_blocks,
        num_comp_exp_bits=num_comp_exp_bits,
        density=density,
        flag_profile=flag_profile,
        flag_info=flag_info,
        flag_tensor_save=flag_tensor_save,
        flag_validation=flag_validation,
        flag_overlap=flag_overlap,
        flag_all_weight_on_host=flag_all_weight_on_host,
        flag_breakdown=flag_breakdown,
        flag_no_gpu_cache=flag_no_gpu_cache,
    )

    tokenizer = llm.get_tokenizer()

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # multi-GPU'

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    ## sharegpt
    prompts = get_test_inputs(prompt_len, num_prompts, tokenizer)
    text_prompts = [tokenizer.decode(prompt) for prompt in prompts]
    input_tokens_lens = [len(prompt) for prompt in prompts]

    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        ignore_eos=True,
        max_tokens=gen_len,
    )

    print("======= <start> =======")
    print(f"model: {model_name}")
    print(f"dataset: sharegpt")
    print(f"num_prompts: {num_prompts}")
    print(f"tensor_parallel_size: 1")
    print(f"seed: {seed}")
    print(f"gen_len: {gen_len}")
    print(f"average seq_len: {np.mean(input_tokens_lens):.2f}")
    print()

    # for micro batching validation
    if mb_sizes is not None:
        mb_sizes = list(map(int, mb_sizes))
        KVControl().mb_sizes = mb_sizes

    complex: list[str, int] = []  # (prompt, token_len)
    for prompt, token_lens in zip(text_prompts, input_tokens_lens):
        complex.append((prompt, token_lens))
    complex.sort(key=lambda x: x[1])  # Sort by token_len
    text_prompts = [x[0] for x in complex]
    input_tokens_lens = [x[1] for x in complex]

    with Timer() as t:
        outputs = llm.generate(text_prompts, sampling_params)

    llm.join_process()

    for i in range(len(text_prompts)):
        if flag_print_prompt:
            print("======= <prompts> =======")
            print(f"[{i}][{input_tokens_lens[i]} tokens] {text_prompts[i]}")
            print()

        if flag_print_output:
            printwc(Colors.GREEN, f"[output {i}]:")
            print(outputs[i].outputs[0].text)
            print("======= <end> =======")
            print()

    print("==== iter times ====")
    ctrl = KVControl()
    time_prefill_ms = 0
    time_decode_ms = 0
    time_total_ms = t.to_ms()
    for i, iter_log in enumerate(ctrl.iter_logs):
        is_prefill = iter_log.is_prefill
        time_ms = iter_log.time_ms
        if is_prefill:
            time_prefill_ms += time_ms
        else:
            time_decode_ms += time_ms
        suffix = "(prefill)" if is_prefill else ""
        print(f"[{i}] {time_ms:,} ms {suffix}")
    print("======= <end> =======")
    print(f"model: {model_name}")
    print(f"num_prompts (n): {num_prompts}")
    print(f"prompt_len (l): {prompt_len}")
    print(f"gen_len (g): {gen_len}")
    print(f"kvc_ratio (r): {kvc_ratio:.2f}")
    print(f"max_num_prefill_tokens (pt): {max_num_prefill_tokens}")
    print(f"max_num_load_tokens (lt): {max_num_load_tokens}")
    print(f"seed: {seed}")
    print(f"average seq_len: {np.mean(input_tokens_lens):.2f}")
    print()

    print(f"Elapsed time: {t.to_ms():,} ms")
    print(f"prefill: {time_prefill_ms:,} ms")
    print(f"decode: {time_decode_ms:,} ms")
    print()

    time_prompt_sec = time_prefill_ms / float(1000)
    time_decode_sec = time_decode_ms / float(1000)
    time_total_sec = time_total_ms / float(1000)
    # num_prompt_iter = float(num_prompt_iter)
    # num_decode_iter = float(num_decode_iter)

    decode_throughput = num_prompts * (gen_len - 1) / max(time_decode_sec, 1e-10)
    print(f"decode_throughput: {decode_throughput:,.2f} tokens/sec")

    stat = MStat()
    stat.add("model", model_name)
    stat.add("num_prompts", num_prompts)
    stat.add("prompt_len", prompt_len)
    stat.add("gen_len", gen_len)
    stat.add("max_num_prefill_tokens", max_num_prefill_tokens)
    stat.add("max_num_load_tokens", max_num_load_tokens)
    stat.add("max_num_recompute_tokens", max_num_recompute_tokens)
    stat.add("seed", seed)
    stat.add("average_seq_len", np.mean(input_tokens_lens))
    stat.add("elapsed_time_sec", time_total_sec)
    stat.add("prefill_time_sec", time_prompt_sec)
    stat.add("decode_time_sec", time_decode_sec)
    stat.add("decode_throughput", decode_throughput)
    stat.print()

    # te = TensorExporter()
    # if enable_capture:
    #     te.export("/mnt/codes/capture.code/capture/scripts/validation/tensors/capture/")
    # else:
    #     te.export("/mnt/codes/capture.code/capture/scripts/validation/tensors/vllm/")


if __name__ == "__main__":
    Fire(main)
