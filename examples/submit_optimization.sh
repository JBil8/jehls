#!/bin/bash
#SBATCH --job-name=opt_ehl
#SBATCH --partition=b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=6:00:00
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
# NOTE: N and NT_total are kept moderate because the whole NT_total-step sim +
# backward pass is traced as ONE XLA program (jax.value_and_grad through the
# unrolled sim), so compile time scales with NT_total and is the binding
# constraint. VRAM is fine: the double jax.checkpoint plus implicit-diff CG
# keeps the backward program's XLA temp to ~420 MiB vs ~53 MiB forward-only at
# N=512 (2-chunk sweep; the smi peak including the ~640 MiB context floor is
# 918 -> 1416 MiB). See benchmarks/memory_profile.sh for the full three-tier
# memory report.
uv run python optimize.py \
--scenario tribology \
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
