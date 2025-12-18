#!/bin/bash

# Define array
# max_batch_sizes=(8 16 24 32 40 48 56 64 72 88 104 128 160 192 208 224 242 256)
max_batch_sizes=(224)
# max_batch_sizes=(256)

# Loop through each value
for size in "${max_batch_sizes[@]}"
do
    echo "Executing with max-batch-size=$size"
    python -u batching-throughput-dummy-fire.py --max-batch-size $size | tee ./results/log/$size.txt
# done