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

# Execute Optimization: 12-mode Zernike slider topography (stationary /
# Eulerian pattern -> time-independent geometry, clean steady state for the
# friction objective). The design injects the pattern config, so no
# --pattern_* flags apply. Physics mirrors the recorded chevron campaign
# (submit_optimization_tribology.sh) so the two design spaces stay comparable.
uv run python optimize.py \
    --scenario tribology \
    --design zernike_slider \
    --objective tribology_friction \
    --maximize False \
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
    --num_steps 60 \
    --lr 0.1 \
    --warmup_chunks 14 \
    --base_dir $SCRATCH_DIR/results > opt.out 2> opt.err
