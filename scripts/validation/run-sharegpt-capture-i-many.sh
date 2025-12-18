# Fixed parameters
FIXED_PARAMS="-t nvtx,cuda,osrt,cudnn,cublas --capture-range-end stop -c cudaProfilerApi --cudabacktrace=true --stats=true -f true --backtrace dwarf"

# Execute nsys profile command with user input parameters
# nsys profile $FIXED_PARAMS -o prof.nsys-rep python run-sharegpt.py \
python run-sharegpt.py \
    --model opt-6.7b \
    --seed 0 \
    --gpu-memory_utilization 0.85 \
    --num-prompts 6 \
    --max-tokens 4 \
    --flag-profile \
    --enable-capture \
    --flag-overlap \
    --flag-all-weight-on-host \
    --flag-info \
    --flag-turn-on-icache \
    --kvc-ratio 0.0 \
    --flag-print-output \
    --flag-validation \
    --flag-tensor-save \
    --max-num-micro-batches 16 \
	--max-num-prefill-tokens 8192 \
    --max-num-recompute-tokens 8192