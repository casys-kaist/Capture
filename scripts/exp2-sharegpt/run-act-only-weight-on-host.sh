#!/bin/bash

# Define array
class="act-only-weight-on-host"

model_names=("opt-6.7b" "opt-13b" "opt-30b")
num_prompts=(128 256 512 1024)
prompt_len=(128 256 512 1024)
gen_len=(2 128 256 512)
host_memory_size_GB=(64)

# Loop through each value
for model in "${model_names[@]}"
do
    for n in "${num_prompts[@]}"
    do
        for l in "${prompt_len[@]}"
        do
            for g in "${gen_len[@]}"
            do
                for m in "${host_memory_size_GB[@]}"
                do
                    echo "Executing with $class-$model-n$n-l$l-g$g-m$m GB"
                    python -u exp1-decoding-throughput-$class.py --exp-name $class --model $model --num-prompts $n --prompt-len $l --gen-len $g --host-mem-size-GB $m | tee ./res/log/$class-$model-n$n-l$l-g$g-m$m.txt
                # done
            done
        done
    done
done