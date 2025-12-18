#!/bin/bash

# Define array
# class=("vllm" "act-only" "act-only-weight-on-host" "capture" "capture-weight-on-host")
# num_prompts=(128 256 512 1024)
# prompt_len=(128 256 512 1024)
# gen_len=(2 128 256 512)
# host_memory_size_GB=(64 128 192)

exp_name="vllm"
num_prompts=64
prompt_len=1024
gen_len=2
host_memory_size_GB=150
# max_num_recompute_tokens=(0 665 1664 3328 6656 13312 19968 26624 33280)
max_num_recompute_tokens=(19968 33280)
# Uses approximately 480 GB of memory

model="opt-30b"

n=$((num_prompts))
l=$((prompt_len))
g=$((gen_len))
m=$((host_memory_size_GB))

# Loop through each value
for r in "${max_num_recompute_tokens[@]}"
do
    echo "Executing with $exp_name-$model-n$n-l$l-g$g-m$m GB-r$r"
    CUDA_VISIBLE_DEVICES=3 python -u motiv-recompute.py --exp-name $exp_name --model $model --num-prompts $n --prompt-len $l --gen-len $g --host-mem-size-GB $m --max-num-recompute-tokens $r | tee ./res/log/$exp_name-$model-n$n-l$l-g$g-m$m-r$r.txt
# done