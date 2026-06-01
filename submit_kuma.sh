#!/bin/bash
#SBATCH --job-name=jax_ehl_2d
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --partition=h100
#SBATCH --time=2:00:00
#SBATCH --output=logs/ehl_%j.out
#SBATCH --error=logs/ehl_%j.err

# Exit on error
set -e

module purge
module load nvhpc/24.7-mpi
module load cuda/12.5.1

mkdir -p logs

# Sync the uv environment (installs dependencies from pyproject.toml)
uv sync

# Run the simulation
uv run python main_gpu.py
