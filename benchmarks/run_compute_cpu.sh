#!/bin/bash
#SBATCH --job-name=compute_scale
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=benchmarks/compute_scale_%j.out

OUT_FILE="benchmarks/compute_results.csv"
rm -f $OUT_FILE

echo "Starting Compute-Bound CPU scaling test..."
N=8192

for THREADS in 1 4 8 18 36; do
    export OMP_NUM_THREADS=$THREADS
    export OPENBLAS_NUM_THREADS=$THREADS
    export MKL_NUM_THREADS=$THREADS
    
    # Taskset pinning
    CORE_MAX=$((THREADS - 1))
    CORE_MASK="0-${CORE_MAX}"
    
    PYTHONPATH=. taskset -c $CORE_MASK uv run python benchmarks/benchmark_compute.py --N $N --device cpu --out $OUT_FILE
done