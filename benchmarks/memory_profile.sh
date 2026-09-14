#!/bin/bash
#SBATCH --job-name=ehl_mem_scale
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=benchmarks/mem_scale_%j.out

module purge

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export JAX_PLATFORM_NAME=cuda
export JAX_ENABLE_X64="True"
export PYTHONUNBUFFERED=1

echo "Grid Size (N) | Peak VRAM (MiB)"
echo "---------------------------------"

# Iterate through resolution scales
for N in 128 256 512 1024 2048 4096 8192; do
    LOG_FILE="mem_n${N}.log"
    
    # Poll GPU memory every 100ms in the background
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > $LOG_FILE &
    SMI_PID=$!

    # Run minimal simulation to trigger JIT compilation and one chunk execution.
    # We disable exit-on-error (set +e) temporarily so an OOM at N=8192 doesn't kill the bash script.
    set +e
    uv run python main.py \
        --scenario tribology \
        --scheme load_control \
        --stokes 1.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N $N \
        --NT_ini 2 \
        --NT_total 100 \
        --beta_sliding 1.0 \
        --target_load 2.09 \
        --use_pc True \
        --chunk_size 100 > /dev/null 2>&1
    STATUS=$?
    set -e

    # Stop the memory logger
    kill $SMI_PID
    wait $SMI_PID 2>/dev/null || true

    # Evaluate results
    if [ $STATUS -ne 0 ]; then
        echo "$N | CRASH (Likely OOM)"
    else
        PEAK=$(sort -nr $LOG_FILE | head -n 1)
        echo "$N | $PEAK"
    fi

    rm -f $LOG_FILE
done


# for the impact case use

#         --scenario impact \
#         --scheme inertial \
#         --stokes 1.0 \
#         --shape_type axisymmetric \
#         --dt 0.001 \
#         --L 4.0 \
#         --N $N \
#         --NT_ini 2 \
#         --NT_total 100 \
#         --chunk_size 100 > /dev/null 2>&1