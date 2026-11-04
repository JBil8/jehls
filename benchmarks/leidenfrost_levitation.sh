#!/bin/bash
#SBATCH --job-name=ehl_leidenfrost_sweep
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/ehl_%j.out

# Exit on error
set -e

# Sbatch spools the batch script, so $0 does not point at the repo copy;
# restore the invocation directory (submit from the repo root)
cd "${SLURM_SUBMIT_DIR:-.}"

module purge

# GPU/JAX specific optimizations
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export JAX_PLATFORM_NAME=cuda
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export JAX_ENABLE_X64="True"
export PYTHONUNBUFFERED=1

SCRATCH_DIR="/scratch/$USER/jax_ehl_3d"

# Logarithmically spaced array spanning 5 orders of magnitude
LAMBDA_LF_VALUES=(0.00001 0.0001 0.001 0.01 0.1 1.0)

for LAMBDA_LF_VAL in "${LAMBDA_LF_VALUES[@]}"; do
    echo "Running simulation with thermal_factor = $LAMBDA_LF_VAL"
    uv run python main.py \
        --scenario leidenfrost \
        --scheme load_control \
        --stokes 1.0 \
        --shape_type axisymmetric \
        --aspect_ratio 1.0 \
        --dt 0.02 \
        --L 6.0 \
        --N 1024 \
        --n 2.0 \
        --NT_ini 300 \
        --NT_total 12000 \
        --chunk_size 200 \
        --max_iter 100 \
        --tolerance 1e-7 \
        --target_load 2.0943951 \
        --thermal_factor $LAMBDA_LF_VAL \
        --base_dir $SCRATCH_DIR/results
done

echo "Parameter sweep complete."