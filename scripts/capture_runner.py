from typing import Literal
from vllm import LLM, SamplingParams, KVControl, IterationLog
from fire import Fire
from dataclasses import dataclass, field

from transformers import PreTrainedTokenizer

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from _internal.llmeval import EvaluatorFactory, ShareGPTEvaluator, LLMEvalRequest
from _internal.pymemorial import MStat, MTimer, Colors, printwc

import random
import torch
import numpy as np
import time
import enum

from vllm.capture_constant import CaptureConstant


def get_test_inputs(prompt_len: int, num_prompts: int, tokenizer: PreTrainedTokenizer):
    prompts = ["Paris is the capital city of"]
    input_ids = tokenizer(
        prompts,
        padding="max_length",
        max_length=prompt_len,
    ).input_ids
    return (input_ids[0],) * num_prompts


def get_test_inputs_random_length(
    prompt_len: int, num_prompts: int, tokenizer: PreTrainedTokenizer
):
    prompts = ["Paris is the capital city of"]
    input_ids = tokenizer(
        prompts,
        padding="max_length",
        max_length=random.randint(1, prompt_len),
    ).input_ids
    return (input_ids[0],) * num_prompts


@dataclass
class CapturePrompt:
    dataset: str = None
    num_prompts: int = None
    prompt_len: int = None

    prompts: list[str] = field(default_factory=list)
    prompt_token_lens: list[int] = field(default_factory=list)

    answers: list[str] = field(default_factory=list)
    answer_token_lens: list[int] = field(default_factory=list)

    def sort(self):
        pass

    @staticmethod
    def create(
        dataset: str,
        num_prompts: int,
        prompt_len: int = None,
        tokenizer: PreTrainedTokenizer = None,
        seed: int = 0,
    ):
        match dataset:
            case "dummy":
                return CapturePrompt.create_dummy(num_prompts, prompt_len, tokenizer)

            case "dummy-random-length":
                return CapturePrompt.create_dummy_random_length(
                    num_prompts, prompt_len, tokenizer
                )

            case "sharegpt":
                return CapturePrompt.create_sharegpt(num_prompts, tokenizer, seed)

    @staticmethod
    def create_dummy(num_prompts: int, prompt_len: int, tokenizer: PreTrainedTokenizer):
        prompt_tokens = get_test_inputs(prompt_len, num_prompts, tokenizer)
        prompts = [tokenizer.decode(prompt) for prompt in prompt_tokens]
        prompt_token_lens = [len(prompt) for prompt in prompt_tokens]
        return CapturePrompt(
            "dummy", num_prompts, prompt_len, prompts, prompt_token_lens
        )

    @staticmethod
    def create_dummy_random_length(
        num_prompts: int, prompt_len: int, tokenizer: PreTrainedTokenizer
    ):
        prompt_tokens = get_test_inputs(prompt_len, num_prompts, tokenizer)
        prompts = [tokenizer.decode(prompt) for prompt in prompt_tokens]
        prompt_token_lens = [len(prompt) for prompt in prompt_tokens]
        return CapturePrompt(
            "dummy-random-length", num_prompts, prompt_len, prompts, prompt_token_lens
        )

    @staticmethod
    def create_sharegpt(
        num_prompts: int, tokenizer: PreTrainedTokenizer, seed: int = 0, sorted=False
    ):
        # sorted is True => sort in ascending order by prompt_token_len
        evaluator: ShareGPTEvaluator = EvaluatorFactory.create_sharegpt(
            tokenizer, seed=seed
        )

        reqs: list[LLMEvalRequest] = []
        for req in evaluator.create_requests(
            num_requests=num_prompts, num_turns=2, max_token_len=2048
        ):
            reqs.append(req)

        if sorted:
            reqs.sort(key=lambda x: len(x.prompt_tokens))

        prompts = []
        prompt_token_lens = []
        answers = []
        answer_token_lens = []
        for req in reqs:
            prompts.append(req.prompt)
            prompt_token_lens.append(len(req.prompt_tokens))
            answers.append(req.answer)
            answer_token_lens.append(len(req.answer_tokens))

        return CapturePrompt(
            "sharegpt",
            num_prompts=num_prompts,
            prompt_len=None,
            prompts=prompts,
            prompt_token_lens=prompt_token_lens,
            answers=answers,
            answer_token_lens=answer_token_lens,
        )


def run_capture(
    model: str = "opt-6.7b",
    dataset: str = Literal["dummy", "dummy-random-length"],
    gen_mode: Literal["fixed", "variable"] = "fixed",
    num_prompts: int = 1,
    prompt_len: int = 1,
    gen_len: int = 2,
    seed=None,
    enable_capture: bool = False,
    flag_turn_on_icache: bool = False,
    flag_async_load_merging: bool = False,
    flag_mixed_attn_cache: bool = False,
    flag_allocate_by_balance: bool = False,
    flag_batching_by_balance: bool = False,
    kvc_ratio: float = 1.0,
    gpu_memory_utilization: float = 0.9,
    max_batch_size: int = None,
    max_num_batched_tokens: int = 4096,
    max_num_load_act_tokens: int = 0,
    max_num_load_kv_tokens: int = 0,
    max_num_store_act_tokens: int = 0,
    max_num_store_kv_tokens: int = 0,
    max_num_micro_batches: int = 1,
    max_num_recompute_tokens: int = None,
    num_host_kv_blocks: int = 0,
    num_host_act_blocks: int = 0,
    large_block_size: int = 0,
    host_mem_size_GB: int = None,
    max_num_requests: int = 0,
    max_num_mb_requests: int = 0,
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
    path_result: str = None,
    exp_name: str = None,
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

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # multi-GPU'

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # TODO(shlee): Add logic to allocate the number of host blocks based on memory GB input
    llm = LLM(
        model=model_path,
        model_name=model_name,
        seed=seed,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_capture=enable_capture,
        max_batch_size=max_batch_size,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_load_act_tokens=max_num_load_act_tokens,
        max_num_load_kv_tokens=max_num_load_kv_tokens,
        max_num_store_act_tokens=max_num_store_act_tokens,
        max_num_store_kv_tokens=max_num_store_kv_tokens,
        max_num_micro_batches=max_num_micro_batches,
        max_num_recompute_tokens=max_num_recompute_tokens,
        flag_turn_on_icache=flag_turn_on_icache,
        flag_async_load_merging=flag_async_load_merging,
        flag_mixed_attn_cache=flag_mixed_attn_cache,
        flag_allocate_by_balance=flag_allocate_by_balance,
        flag_batching_by_balance=flag_batching_by_balance,
        kvc_ratio=kvc_ratio,
        num_host_kv_blocks=num_host_kv_blocks,
        num_host_act_blocks=num_host_act_blocks,
        large_block_size=large_block_size,
        host_mem_size_GB=host_mem_size_GB,
        max_num_requests=max_num_requests,
        max_num_mb_requests=max_num_mb_requests,
        flag_profile=flag_profile,
        flag_info=flag_info,
        flag_tensor_save=flag_tensor_save,
        flag_validation=flag_validation,
        flag_overlap=flag_overlap,
        flag_all_weight_on_host=flag_all_weight_on_host,
        flag_breakdown=flag_breakdown,
        flag_no_gpu_cache=flag_no_gpu_cache,
    )

    tokenizer: PreTrainedTokenizer = llm.get_tokenizer()

    reqs: CapturePrompt = CapturePrompt.create(
        dataset, num_prompts, prompt_len, tokenizer, seed
    )

    if gen_mode == "fixed":
        sampling_params = SamplingParams(
            temperature=0.8,
            top_p=0.95,
            ignore_eos=True,
            max_tokens=gen_len,
        )
        # Measure only decoding, excluding prefill throughput
        num_gen_tokens = (gen_len - 1) * num_prompts

    elif gen_mode == "variable":
        assert len(reqs.answers) == num_prompts
        sampling_params: list[SamplingParams] = []
        num_gen_tokens = 0
        for i in range(num_prompts):
            sampling_params.append(
                SamplingParams(
                    temperature=0.8,
                    top_p=0.95,
                    ignore_eos=True,
                    max_tokens=reqs.answer_token_lens[i],
                )
            )
            # Measure only decoding, excluding prefill throughput
            num_gen_tokens += reqs.answer_token_lens[i] - 1

    print("======= <start> =======")
    print(f"model: {model_name}")
    print(f"gen_mode: {gen_mode}")
    print(f"dataset: {dataset}")
    print(f"num_prompts: {num_prompts}")
    print(f"tensor_parallel_size: 1")
    print(f"seed: {seed}")
    print(f"gen_mode: {gen_mode}")
    print(f"gen_len: {gen_len}")
    print(f"average prompt_len: {np.mean(reqs.prompt_token_lens):.2f}")
    if gen_mode == "variable":
        print(f"average answer_len: {np.mean(reqs.answer_token_lens):.2f}")
        print(f"max_answer_len: {max(reqs.answer_token_lens)}")
    print()

    # for micro batching validation
    if mb_sizes is not None:
        mb_sizes = list(map(int, mb_sizes))
        KVControl().mb_sizes = mb_sizes

    with MTimer() as t:
        outputs = llm.generate(reqs.prompts, sampling_params)

    llm.join_process()

    for i in range(len(reqs.prompts)):
        if flag_print_prompt:
            print("======= <prompts> =======")
            print(f"[{i}][{reqs.prompt_token_lens[i]} tokens] {reqs.prompts[i]}")
            print()

        if flag_print_output:
            if dataset == "dummy":
                answer_token_len = gen_len
            else:
                answer_token_len = reqs.answer_token_lens[i]

            printwc(Colors.GREEN, f"[output {i}][{answer_token_len} tokens]:")
            print(outputs[i].outputs[0].text)
            print("======= <end> =======")
            print()

    print("==== iter times ====")
    ctrl = KVControl()
    const = CaptureConstant()
    time_prefill_ms = 0
    time_decode_ms = 0
    time_total_ms = t.to_ms()

    num_iter = 0
    num_iter_prefill = 0
    num_iter_decode = 0

    for i, iter_log in enumerate(ctrl.iter_logs):
        is_prefill = iter_log.is_prefill
        time_ms = iter_log.time_ms
        num_iter += 1
        if is_prefill:
            time_prefill_ms += time_ms
            num_iter_prefill += 1
        else:
            time_decode_ms += time_ms
            num_iter_decode += 1
        suffix = "(prefill)" if is_prefill else ""
        print(f"[{i}] {time_ms:,} ms {suffix}")

    ## Output pre/post processing ##
    if max_batch_size is None:
        max_batch_size = 0

    print("======= <end> =======")
    print(f"model: {model_name}")
    print(f"num_prompts (n): {num_prompts}")
    print(f"prompt_len (l): {prompt_len}")
    print(f"gen_len (g): {gen_len}")
    print(f"max_batch_size: {max_batch_size}")
    print(f"max_num_store_act_tokens: {max_num_store_act_tokens}")
    print(f"max_num_store_kv_tokens: {max_num_store_kv_tokens}")
    print(f"max_num_load_act_tokens: {max_num_load_act_tokens}")
    print(f"max_num_load_kv_tokens: {max_num_load_kv_tokens}")
    print(f"seed: {seed}")
    print(f"average seq_len: {np.mean(reqs.prompt_token_lens):.2f}")
    print()

    print(f"Elapsed time: {t.to_ms():,} ms")
    print(f"prefill: {time_prefill_ms:,} ms")
    print(f"decode: {time_decode_ms:,} ms")
    print()

    time_prompt_sec = time_prefill_ms / float(1000)
    time_decode_sec = time_decode_ms / float(1000)
    time_total_sec = time_total_ms / float(1000)

    mean_prefill_latency_ms = time_prefill_ms / float(num_iter_prefill)
    mean_decode_latency_ms = time_decode_ms / float(num_iter_decode)

    decode_throughput = (num_gen_tokens - 1) / max(time_decode_sec, 1e-10)
    print(f"decode_throughput: {decode_throughput:,.2f} tokens/sec")

    stat = MStat()
    stat.add("model", model_name)
    stat.add("dataset", dataset)
    stat.add("num_prompts", num_prompts)
    stat.add("prompt_len", prompt_len)
    stat.add("gen_len", gen_len)
    stat.add("max_batch_size", max_batch_size)
    stat.add("max_recorded_batch_size", const.max_recorded_batch_size)
    stat.add("max_num_store_act_tokens", max_num_store_act_tokens)
    stat.add("max_num_store_kv_tokens", max_num_store_kv_tokens)
    stat.add("max_num_load_act_tokens", max_num_load_act_tokens)
    stat.add("max_num_load_kv_tokens", max_num_load_kv_tokens)
    stat.add("max_num_recompute_tokens", max_num_recompute_tokens)
    stat.add("max_batch_size", max_batch_size)
    stat.add("seed", seed)
    stat.add("average_seq_len", np.mean(reqs.prompt_token_lens))
    stat.add("elapsed_time_sec", time_total_sec)
    stat.add("prefill_time_sec", time_prompt_sec)
    stat.add("decode_time_sec", time_decode_sec)
    stat.add("elapsed_time_ms", time_total_ms)
    stat.add("prefill_time_ms", time_prefill_ms)
    stat.add("decode_time_ms", time_decode_ms)
    stat.add("mean_prefill_latency_ms", mean_prefill_latency_ms)
    stat.add("mean_decode_latency_ms", mean_decode_latency_ms)
    stat.add("decode_throughput", decode_throughput)
    stat.add("exp_name", exp_name)
    stat.add("host_mem_size_GB", host_mem_size_GB)
    stat.print()

    if path_result is not None:
        stat.write(path_result)

    # te = TensorExporter()
    # if enable_capture:
    #     te.export("/mnt/codes/capture.code/capture/scripts/validation/tensors/capture/")
    # else:
    #     te.export("/mnt/codes/capture.code/capture/scripts/validation/tensors/vllm/")


if __name__ == "__main__":
    Fire(run_capture)
