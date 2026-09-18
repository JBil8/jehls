#!/bin/bash
#SBATCH --job-name=ehl_viz
#SBATCH --partition=mig24gb        # Switch to CPU partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --gpus=1
#SBATCH --time=00:10:00
#SBATCH --output=logs/viz_%j.out

# Exit on error
set -e

# Sbatch spools the batch script, so $0 does not point at the repo copy;
# restore the invocation directory (submit from the repo root)
cd "${SLURM_SUBMIT_DIR:-.}"

module purge

# Force JAX to stay on CPU so it doesn't crash searching for non-existent GPUs on this node
export JAX_PLATFORM_NAME=cpu
export JAX_ENABLE_X64="True"
export PYTHONUNBUFFERED="1"


SCRATCH_DIR="/scratch/$USER/jax_ehl_3d"
# Execute Visualization Script
# Adjust arguments to match your actual input file path and output requirements
uv run python src/utils/viz.py \
    --scenario impact \
    --scheme inertial \
    --stokes 1000.0 \
    --shape_type axisymmetric \
    --aspect_ratio 1.0 \
    --dt 0.0005 \
    --L 4.0 \
    --N 512 \
    --n 4.0 \
    --NT_ini 200 \
    --NT_total 10000 \
    --chunk_size 10 \
    --max_iter 50 \
    --tolerance 1e-6 \
    --base_dir $SCRATCH_DIR/results > logs/viz.log 2>&1
