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
    --scenario impact \
    --scheme inertial \
    --stokes 1000.0 \
    --shape_type axisymmetric \
    --aspect_ratio 1.0 \
    --dt 0.0005 \
    --L 4.0 \
    --N 16384 \
    --n 4.0 \
    --NT_ini 200 \
    --NT_total 10000 \
    --chunk_size 100 \
    --max_iter 1000 \
    --mass 1.570796 \
    --tolerance 1e-7 \
    --add_roughness True \
    --roughness_amp 0.02 \
    --grid_save_interval 20 \
    --count_iterations True \
    --base_dir $SCRATCH_DIR/results
    # --profile \
    # --profile_dir $SCRATCH_DIR/.profiling \
