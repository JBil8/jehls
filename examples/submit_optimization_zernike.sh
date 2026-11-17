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

# Sbatch spools the batch script, so $0 does not point at the repo copy;
# restore the invocation directory (submit from the repo root)
cd "${SLURM_SUBMIT_DIR:-.}"

module purge

# Prevents JAX from hoarding 100% of VRAM and crashing cuSolver.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export JAX_PLATFORM_NAME=cuda

# Prevents the backend from hanging while searching for a second GPU.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

# Forces 64-bit precision for the finite volume solver before Python loads.
export JAX_ENABLE_X64="True"

# Forces Python to stream print statements to the .out file immediately.
export PYTHONUNBUFFERED=1

SCRATCH_DIR="/scratch/$USER/jax_ehl_3d"

# Execute Optimization: 12-mode Zernike slider topography (stationary /
# Eulerian pattern -> time-independent geometry, clean steady state for the
# friction objective). The design injects the pattern config, so no
# --pattern_* flags apply. Physics mirrors the recorded chevron campaign
# (submit_optimization_tribology.sh) so the two design spaces stay comparable.
uv run python optimize.py \
    --scenario tribology \
    --design zernike_slider \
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
    --lr 0.08 \
    --warmup_chunks 14 \
    --base_dir $SCRATCH_DIR/results > opt.out 2> opt.err
