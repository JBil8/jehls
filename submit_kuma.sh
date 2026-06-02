#!/bin/bash
#SBATCH --job-name=jax_ehl
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=04:00:00

# 1. Load the cluster's CUDA 12 module (verify the exact module name with your HPC docs)
module load cuda/12.2

# 2. Sync the environment with the GPU dependencies
uv sync --extra gpu

# 3. Run the application
uv run python your_main_script.py