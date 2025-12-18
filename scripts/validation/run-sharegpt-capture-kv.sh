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
    --flag-overlap \
    --flag-all-weight-on-host \
    --flag-info \
    --kvc-ratio 1.0 \
    --flag-print-output \
    --max-num-micro-batches 10 \
	--max-num-prefill-tokens 8192 \
    --max-num-recompute-tokens 20000 \
    --num-host-kv-blocks 307 \
    --max-num-requests 400 \
    --max-num-mb-requests 400
    # --flag-no-gpu-cache \
    # --flag-print-prompt \
    # --flag-tensor-save \
    # --flag-validation \
    # --mb_sizes "25,5"