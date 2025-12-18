#!/bin/bash

# Define array
# class=("vllm" "act-only" "act-only-weight-on-host" "capture" "capture-weight-on-host")
# num_prompts=(128 256 512 1024)
# prompt_len=(128 256 512 1024)
# gen_len=(2 128 256 512)
# host_memory_size_GB=(64 128 192)

class=("act-only-weight-on-host" "capture-weight-on-host")
# class=("vllm" "act-only-weight-on-host" "capture-weight-on-host")
num_prompts=(512)
prompt_len=(1984)
gen_len=(64)
host_memory_size_GB=(256)
# Uses approximately 480 GB of memory

model="opt-30b"

# Loop through each value
for n in "${num_prompts[@]}"
do
    for l in "${prompt_len[@]}"
    do
        for g in "${gen_len[@]}"
        do
            for m in "${host_memory_size_GB[@]}"
            do
                for c in "${class[@]}"
                do
                    echo "Executing with $c-$model-n$n-l$l-g$g-m$m GB"
                    CUDA_VISIBLE_DEVICES=3 python -u exp1-decoding-throughput-$c.py --exp-name $c --model $model --num-prompts $n --prompt-len $l --gen-len $g --host-mem-size-GB $m | tee ./res/log/$c-$model-n$n-l$l-g$g-m$m.txt
                    # sleep 1m
                done
            done
        done
    done
done
