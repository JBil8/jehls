#!/bin/bash
#SBATCH --job-name=ehl_3d
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/ehl_%j.out

# Exit on error
set -e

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
# Force JAX use of cuda
export JAX_PLATFORM_NAME="cuda"

# Forces Python to stream print statements to the .out file immediately.
export PYTHONUNBUFFERED=1

# This will complete instantly because you already ran it on the login node.
#uv sync

SCRATCH_DIR="/scratch/$USER/jax_ehl_3d"

# 5. Execute Simulation
uv run python main.py \
    --scenario impact \
    --scheme inertial \
    --stokes 1000.0 \
    --shape_type ellipsoid \
    --aspect_ratio 2.0 \
    --dt 0.001 \
    --L 6.0 \
    --N 4096 \
    --n 2.0 \
    --c 0.5 \
    --NT_ini 100 \
    --NT_total 10000 \
    --chunk_size 50 \
    --max_iter 50 \
    --tolerance 1e-6 \
    --base_dir $SCRATCH_DIR/results > $SCRATCH_DIR/run.out 2> $SCRATCH_DIR/run.err 
    # --profile \
    # --profile_dir $SCRATCH_DIR/.profiling \