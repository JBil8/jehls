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

# Execute Optimization: maximize the restitution coefficient of a ring-defect
# impact. The design injects the pattern config, so no --pattern_* flags apply.
uv run python optimize.py \
    --scenario impact \
    --design ring_defect \
    --objective impact_restitution \
    --initial_impact_velocity -1.0 \
    --maximize True \
    --num_steps 50 \
    --lr 0.1 \
    --scheme inertial \
    --stokes 100.0 \
    --shape_type axisymmetric \
    --aspect_ratio 1.0 \
    --dt 0.001 \
    --L 4.0 \
    --N 512 \
    --n 2.0 \
    --NT_ini 100 \
    --NT_total 5000 \
    --chunk_size 100 \
    --max_iter 1000 \
    --tolerance 1e-7 \
    --base_dir $SCRATCH_DIR/results > opt.out 2> opt.err
