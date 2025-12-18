from vllm import LLM, SamplingParams, KVControl, IterationLog
from fire import Fire

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _internal.llmeval import EvaluatorFactory, ShareGPTEvaluator
from _internal.pymemorial import TensorExporter, Colors, printwc, MTimer as Timer

import random
import torch
import numpy as np
import time


def main(
    model: str = "opt-6.7b",
    num_prompts: int = 1,
    max_tokens: int = 2,
    seed=None,
    enable_capture: bool = False,
    flag_turn_on_icache: bool = False,
    kvc_ratio: float = 1.0,
    gpu_memory_utilization: float = 0.9,
    max_paddings: int = 1000000,
    max_num_batched_tokens: int = 4096,
    max_num_prefill_tokens: int = 4096,
    max_num_load_tokens: int = 4096,
    max_num_micro_batches: int = 1,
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
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_prefill_tokens=max_num_prefill_tokens,
        max_num_load_tokens=max_num_load_tokens,
        max_num_micro_batches=max_num_micro_batches,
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
    evaluator: ShareGPTEvaluator = EvaluatorFactory.create_sharegpt(
        tokenizer, seed=seed
    )
    prompt, prompt_tokens = None, None
    text_prompts = []
    input_tokens_lens = []
    for req in evaluator.create_requests(
        num_requests=num_prompts, num_turns=2, max_token_len=2048
    ):
        prompt = req.prompt
        prompt_tokens = req.prompt_tokens
        text_prompts.append(prompt)
        input_tokens_lens.append(len(prompt_tokens))
        # prompt, prompt_tokens = evaluator.truncate_tokens(
        #     prompt_tokens, max_token_len=l + g
        # )

    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        ignore_eos=True,
        max_tokens=max_tokens,
    )

    print("======= <start> =======")
    print(f"model: {model_name}")
    print(f"dataset: sharegpt")
    print(f"num_prompts: {num_prompts}")
    print(f"tensor_parallel_size: 1")
    print(f"seed: {seed}")
    print(f"max_tokens: {max_tokens}")
    print(f"average seq_len: {np.mean(input_tokens_lens):.2f}")
    print()

    if not enable_capture:
        # Execute only when running vllm
        mb_start_indices = [0]
        complex: list[str, int] = []  # (prompt, token_len)
        for prompt, token_lens in zip(text_prompts, input_tokens_lens):
            complex.append((prompt, token_lens))
        complex.sort(key=lambda x: x[1])  # Sort by token_len
        text_prompts = [x[0] for x in complex]
        input_tokens_lens = [x[1] for x in complex]
        outputs = []
        for mb_idx in range(len(mb_start_indices)):
            start = mb_start_indices[mb_idx]
            if mb_idx == len(mb_start_indices) - 1:
                end = len(complex)
            else:
                end = mb_start_indices[mb_idx + 1]
            # Split text_prompt into mb using mb_start_indices
            vllm_text_prompts = [x[0] for x in complex[start:end]]
            KVControl().curr_iter = 0
            KVControl().curr_mb_idx = mb_idx
            with Timer() as t:
                outputs.extend(llm.generate(vllm_text_prompts, sampling_params))

    else:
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
    print(f"Elapsed time: {t.to_ms():,} ms")
    print(f"prefill: {time_prefill_ms:,} ms")
    print(f"decode: {time_decode_ms:,} ms")
    print()

    te = TensorExporter()
    if enable_capture:
        te.export("./results/validation/tensors/capture/")
    else:
        te.export("./results/validation/tensors/vllm/")


if __name__ == "__main__":
    Fire(main)
