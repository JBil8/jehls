#!/bin/bash
#SBATCH --job-name=ehl_bench_cpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=benchmarks/cpu_bench_%j.out

OUT_FILE="benchmarks/cpu_results.csv"
rm -f $OUT_FILE

echo "Starting CPU scaling benchmark with taskset and XLA limits..."

for N in 512 1024 2048 4096; do
    for THREADS in 1 4 8 18 36 72; do
        export OMP_NUM_THREADS=$THREADS
        export OPENBLAS_NUM_THREADS=$THREADS
        export MKL_NUM_THREADS=$THREADS
        
        # Strictly limit JAX's internal thread pool size
        export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true --intra_op_parallelism_threads=$THREADS"
        
        # Define core range: e.g., THREADS=4 -> cores 0-3
        CORE_MAX=$((THREADS - 1))
        CORE_MASK="0-${CORE_MAX}"
        
        # Physically pin the restricted thread pool to the specific cores
        PYTHONPATH=. taskset -c $CORE_MASK uv run python benchmarks/benchmark_hardware.py --N $N --device cpu --out $OUT_FILE
    done
done