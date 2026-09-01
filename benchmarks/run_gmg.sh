#!/bin/bash
#SBATCH --job-name=gmg_bench
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/bench_%j.out

# Exit on error
set -e

module purge

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export JAX_PLATFORM_NAME=cuda
    
# Prevents the backend from hanging while searching for a second GPU.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

# Forces 64-bit precision for the finite volume solver before Python loads.
export JAX_ENABLE_X64="True"

# Forces Python to stream print statements to the .out file immediately.
export PYTHONUNBUFFERED=1

# Add current directory to Python path and execute the benchmark
PYTHONPATH=. uv run python benchmarks/benchmark_gmg.py