# Fixed parameters
FIXED_PARAMS="-t nvtx,cuda,osrt,cudnn,cublas --capture-range-end stop -c cudaProfilerApi --cudabacktrace=true --stats=false -f true --backtrace dwarf"

# Execute nsys profile command with user input parameters
# nsys profile $FIXED_PARAMS -o prof.nsys-rep --gpu-metrics-device all python run-sharegpt.py \
# nsys profile $FIXED_PARAMS -o prof.nsys-rep --gpu-metrics-device 0 python run-sharegpt.py \
python run-sharegpt.py \
    --model opt-30b \
    --seed 0 \
    --gpu-memory_utilization 0.8 \
    --num-prompts 128 \
    --max-tokens 3 \
    --flag-profile \
    --enable-capture \
    --flag-turn-on-icache \
    --flag-overlap \
    --flag-all-weight-on-host \
    --flag-info \
    --kvc-ratio 0.0 \
    --flag-print-output \
    --max-num-micro-batches 12 \
	--max-num-prefill-tokens 8192 \
    --max-num-recompute-tokens 25000 \
    --num-host-i-blocks 3072 \
    --max-num-requests 400 \
    --max-num-mb-requests 400
    # --flag-no-gpu-cache \
    # --flag-tensor-save \
    # --flag-validation \
    # --flag-print-prompt \
    # --mb_sizes "25,5"
