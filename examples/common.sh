#!/bin/bash
# Shared EPFL Slurm/JAX setup, sourced by the example batch scripts.
# Submit from the repository root: Slurm spools the batch script to a temporary
# path, so $0/$(dirname "$0") does not point at the repo copy.
set -e

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs

if command -v module >/dev/null 2>&1; then
    module purge
fi

export JAX_PLATFORM_NAME="${JAX_PLATFORM_NAME:-cuda}"
if [ "$JAX_PLATFORM_NAME" = "cuda" ]; then
    # Prevent JAX from hoarding all VRAM and hanging while probing GPUs.
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    export XLA_PYTHON_CLIENT_ALLOCATOR=platform
    export NCCL_P2P_DISABLE=1
    export NCCL_IB_DISABLE=1
fi

# Force 64-bit precision before Python loads and stream output immediately.
export JAX_ENABLE_X64="True"
export PYTHONUNBUFFERED=1

# Override for a different site or scratch layout.
SCRATCH_DIR="${SCRATCH_DIR:-/scratch/$USER/jax_ehl_3d}"
