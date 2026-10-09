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

# Execute Optimization
uv run python optimize.py \
    --scenario impact \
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
