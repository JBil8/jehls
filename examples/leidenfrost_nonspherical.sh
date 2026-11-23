#!/bin/bash
#SBATCH --job-name=ehl_3d
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/ehl_%j.out

# Exit on error
set -e

# Shared cluster/JAX setup (submit from the repo root)
source "${SLURM_SUBMIT_DIR:-.}/examples/common.sh"

# Execute Simulation
uv run python main.py \
    --scenario leidenfrost \
    --scheme load_control \
    --stokes 1.0 \
    --shape_type lobe \
    --n_lobs 3 \
    --A_lobs 0.1 \
    --aspect_ratio 1.5 \
    --dt 0.02 \
    --L 6.0 \
    --N 1024 \
    --n 2.0 \
    --NT_ini 300 \
    --NT_total 3000 \
    --chunk_size 200 \
    --max_iter 100 \
    --tolerance 1e-7 \
    --target_load 2.0943951 \
    --thermal_factor 0.001 \
    --base_dir $SCRATCH_DIR/results
    # --profile \
    # --profile_dir $SCRATCH_DIR/.profiling \
