#!/bin/bash
#SBATCH --job-name=ehl_3d
#SBATCH --partition=b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/ehl_%j.out

# Exit on error
set -e

# Shared cluster/JAX setup (submit from the repo root)
source "${SLURM_SUBMIT_DIR:-.}/examples/common.sh"

# Execute Simulation
uv run python main.py \
    --scenario tribology \
    --scheme load_control \
    --stokes 10.0 \
    --shape_type axisymmetric \
    --aspect_ratio 1.0 \
    --dt 0.001 \
    --L 4.0 \
    --N 1024 \
    --n 2.0 \
    --NT_ini 100 \
    --NT_total 6000 \
    --chunk_size 50 \
    --max_iter 1000 \
    --mass 1.570796 \
    --tolerance 1e-7 \
    --add_roughness True \
    --roughness_amp 0.02 \
    --target_load 2.09 \
    --beta_sliding 1.0 \
    --count_iterations True \
    --base_dir $SCRATCH_DIR/results
    # --profile \
    # --profile_dir $SCRATCH_DIR/.profiling \
