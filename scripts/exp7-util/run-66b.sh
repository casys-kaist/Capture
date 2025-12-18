#!/bin/bash

# Define array

class=("act-only" "capture" "capture-allocate" "capture-batching")
# class=("vllm" "capture-weight-on-host" "act-only-weight-on-host")
num_prompts=(128) # 32
prompt_len=(1024)
gen_len=(2)
host_memory_size_GB=(384)
# Uses approximately 480 GB of memory

model="opt-66b"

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
                    CUDA_VISIBLE_DEVICES=3 python -u exp6-sche-ablation-$c.py --exp-name $c --model $model --num-prompts $n --prompt-len $l --gen-len $g --host-mem-size-GB $m | tee ./res/log/$c-$model-n$n-l$l-g$g-m$m.txt
                # done
            done
        done
    done
done
