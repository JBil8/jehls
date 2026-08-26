#!/bin/bash
#SBATCH --job-name=ehl_bench_cpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=benchmarks/cpu_bench_%j.out

OUT_FILE="benchmarks/cpu_results.csv"

# Clear old results
rm -f $OUT_FILE

echo "Starting CPU scaling benchmark..."

for N in 128 256 512 1024 2048 4096; do
    for THREADS in 1 4 8 18 36 72; do
        export OMP_NUM_THREADS=$THREADS
        export OPENBLAS_NUM_THREADS=$THREADS
        export MKL_NUM_THREADS=$THREADS
        export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$THREADS"

        PYTHONPATH=. uv run python benchmarks/benchmark_hardware.py --N $N --device cpu --out $OUT_FILE
    done
done