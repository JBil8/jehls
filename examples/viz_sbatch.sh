#!/bin/bash
#SBATCH --job-name=ehl_viz
#SBATCH --partition=mig24gb   
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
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
# The hashed args (scenario, scheme, stokes, shape, dt, L, N, n, roughness)
# must match the simulation run exactly to resolve its run dir; chunk_size
# and grid_save_interval must match for the snapshot->scalar time mapping.
uv run python src/utils/viz.py \
    --scenario impact \
    --scheme inertial \
    --stokes 1000.0 \
    --shape_type axisymmetric \
    --aspect_ratio 1.0 \
    --dt 0.001 \
    --L 4.0 \
    --N 1024 \
    --n 4.0 \
    --NT_ini 100 \
    --NT_total 5000 \
    --chunk_size 50 \
    --max_iter 100 \
    --mass 1.570796 \
    --tolerance 1e-7 \
    --base_dir $SCRATCH_DIR/results > logs/viz.log 2>&1
