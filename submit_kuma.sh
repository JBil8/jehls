#!/bin/bash
#SBATCH --job-name=jax_test
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus=1
#SBATCH --time=02:20:00
#SBATCH --output=jax_test_%j.out

# Exit on error
set -e

# Purge cluster modules to prevent LD_LIBRARY_PATH collisions
module purge

# XLA Flags for Stable GPU Execution
export XLA_FLAGS="--xla_force_host_platform_device_count=$SLURM_CPUS_PER_TASK"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform

# Sync the environment strictly based on pyproject.toml
uv sync

# Run the application
uv run python main_gpu.py