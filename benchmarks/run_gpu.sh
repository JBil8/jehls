#!/bin/bash
#SBATCH --job-name=ehl_bench_gpu
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=benchmarks/gpu_bench_%j.out

#do NOT load system CUDA modules, it will conflict with the environment CUDA version
module purge

export JAX_ENABLE_X64="True"

OUT_FILE="benchmarks/gpu_results.csv"

# Clear old results
rm -f $OUT_FILE

echo "Starting GPU scaling benchmark..."

# Thread counts do not apply to GPU, just loop the grid sizes
for N in 128 256 512 1024 2048 4096 8192 16384; do
    uv run python benchmarks/benchmark_hardware.py --N $N --device gpu --out $OUT_FILE
done