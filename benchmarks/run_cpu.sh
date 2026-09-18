#!/bin/bash
#SBATCH --job-name=ehl_bench_cpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=23:00:00
#SBATCH --output=benchmarks/cpu_bench_%j.out

OUT_FILE="benchmarks/cpu_results.csv"
rm -f $OUT_FILE

echo "Starting CPU scaling benchmark with taskset and XLA limits..."

for N in 128 256 512 1024 2048 4096 8192; do
    if [ "$N" -le 1024 ]; then
        THREADS_LIST="1 4 8 18 36 72"
    else
        THREADS_LIST="36"
    fi

    for THREADS in $THREADS_LIST; do
        export JAX_PLATFORMS=cpu
        export JAX_ENABLE_X64="True"
        export OMP_NUM_THREADS=$THREADS
        export OPENBLAS_NUM_THREADS=$THREADS
        export MKL_NUM_THREADS=$THREADS
        
        # Keep only the base Eigen flag
        export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true"
        
        # Define core range: e.g., THREADS=4 -> cores 0-3
        CORE_MAX=$((THREADS - 1))
        CORE_MASK="0-${CORE_MAX}"
        
        taskset -c $CORE_MASK uv run python benchmarks/benchmark_hardware.py --N $N --device cpu --out $OUT_FILE
    done
done