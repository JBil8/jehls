#!/bin/bash
#SBATCH --job-name=ehl_3d
#SBATCH --partition=b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/ehl_%j.out

# Exit on error
set -e

# Shared cluster/JAX setup (submit from the repo root)
source "${SLURM_SUBMIT_DIR:-.}/examples/common.sh"

# Top-end grids (N >= 8192) need ~180G of host RAM at compile time and fill
# most of the B200's VRAM; keep --mem high and preallocation off.
# Execute Simulation
uv run python main.py \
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
    --base_dir $SCRATCH_DIR/results
    # --profile \
    # --profile_dir $SCRATCH_DIR/.profiling \
