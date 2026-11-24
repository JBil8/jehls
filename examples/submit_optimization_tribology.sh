#!/bin/bash
#SBATCH --job-name=opt_ehl
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=4:00:00
#SBATCH --output=logs/opt_%j.out

# Exit on error
set -e

# Shared cluster/JAX setup (submit from the repo root)
source "${SLURM_SUBMIT_DIR:-.}/examples/common.sh"

# Execute Optimization: minimize the steady-state friction of a chevron
# texture. The design injects the pattern config, so the --pattern_* flags
# below do NOT feed the loss (active only for standalone main.py runs).
uv run python optimize.py \
    --scenario tribology \
    --design chevron_texture \
    --objective tribology_friction \
    --maximize False \
    --warmup_chunks 14 \
    --num_steps 60 \
    --lr 0.1 \
    --scheme load_control \
    --stokes 1.0 \
    --shape_type axisymmetric \
    --aspect_ratio 1.0 \
    --dt 0.01 \
    --L 4.0 \
    --N 512 \
    --n 2.0 \
    --NT_ini 10 \
    --NT_total 1500 \
    --chunk_size 50 \
    --max_iter 1000 \
    --tolerance 1e-7 \
    --target_load 2.09 \
    --beta_sliding 1.0 \
    --pattern_enable True \
    --pattern_type chevron \
    --wavelength 0.5 \
    --angle 1.4 \
    --pattern_amp 0.1 \
    --base_dir $SCRATCH_DIR/results > opt.out 2> opt.err
