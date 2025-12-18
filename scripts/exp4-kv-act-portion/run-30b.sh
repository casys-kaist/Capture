#!/bin/bash

# Define array

# class=("capture-weight-on-host")
class=("vllm" "capture-weight-on-host")
# class=("vllm" "capture-weight-on-host" "act-only-weight-on-host")
num_prompts=(64) # 32
# prompt_len=(256 510 766 1022 1278 1534 1790 2046)
prompt_len=(510 1022 1534 2046)
gen_len=(2)
host_memory_size_GB=(150)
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
                    CUDA_VISIBLE_DEVICES=3 python -u exp4-kv-act-portion-$c.py --exp-name $c --model $model --num-prompts $n --prompt-len $l --gen-len $g --host-mem-size-GB $m | tee ./res/log/$c-$model-n$n-l$l-g$g-m$m.txt
                    # sleep 1m
                done
            done
        done
    done
done
