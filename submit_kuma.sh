#!/bin/bash
#SBATCH --job-name=jax_ehl_2d
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/ehl_%j.out
#SBATCH --error=logs/ehl_%j.err

# Exit on error
set -e

module purge
module load cuda/12.1.1 # Uncomment if Kuma requires system CUDA instead of pip wheels

# Navigate to your repository
cd /path/to/your/cloned/repo

# Create logs directory if it doesn't exist
mkdir -p logs
mkdir -p results

# Sync the uv environment (installs dependencies from pyproject.toml)
uv sync

# Run the simulation
uv run python main.py