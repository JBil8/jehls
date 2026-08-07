#!/bin/bash
#SBATCH --job-name=ehl_viz
#SBATCH --partition=standard        # Switch to CPU partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8     # Extra CPUs for multi-core rendering / image processing
#SBATCH --mem=32G              # High RAM allocation to comfortably process the 3.5GB dataset
#SBATCH --time=00:10:00
#SBATCH --output=logs/viz_%j.out

# Exit on error
set -e

module purge

# Force JAX to stay on CPU so it doesn't crash searching for non-existent GPUs on this node
export JAX_PLATFORM_NAME=cpu
export JAX_ENABLE_X64="True"
export PYTHONUNBUFFERED="1"
export PYTHONPATH=.
# Execute Visualization Script
# Adjust arguments to match your actual input file path and output requirements
uv run python src/utils/viz.py \
    --scenario impact \
    --scheme inertial \
    --stokes 3000.0 \
    --shape_type axisymmetric \
    --dt 0.001 \
    --L 4.0 \
    --N 2048 \
    --n 2.0 \
    --c 0.5 
