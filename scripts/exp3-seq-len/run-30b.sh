#!/bin/bash

# Define array

# class=("capture-weight-on-host")
class=("vllm" "capture-weight-on-host" "act-only-weight-on-host")
# num_prompts=(64)
num_prompts=(128)
# prompt_len=(1021 1534 2046)
prompt_len=(2045)
gen_len=(3)
host_memory_size_GB=(384)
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
                    CUDA_VISIBLE_DEVICES=3 python -u exp3-seq-len-$c.py --exp-name $c --model $model --num-prompts $n --prompt-len $l --gen-len $g --host-mem-size-GB $m | tee ./res/log/$c-$model-n$n-l$l-g$g-m$m.txt
                    # sleep 1m
                done
            done
        done
    done
done
