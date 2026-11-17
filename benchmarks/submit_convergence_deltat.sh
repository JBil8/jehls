#!/bin/bash
#SBATCH --job-name=ehl_dt
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/ehl_dt_%j.out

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

# Define physical target times
T_INI=0.1
T_MAIN=2.0
NUM_CHUNKS=20

# Array of dt values
DT_VALUES=(0.05 0.01 0.005 0.001 0.0005 0.0001)

for DT in "${DT_VALUES[@]}"; do
    # Calculate integers using awk to handle floating point math safely
    NT_INI=$(awk -v dt="$DT" -v t_ini="$T_INI" 'BEGIN { printf "%.0f", t_ini / dt }')
    NT_TOTAL=$(awk -v dt="$DT" -v t_main="$T_MAIN" 'BEGIN { printf "%.0f", t_main / dt }')

    # Calculate chunk size (bash can do integer division)
    CHUNK_SIZE=$(( NT_TOTAL / NUM_CHUNKS ))

    echo "=========================================================="
    echo "Starting run with dt=$DT"
    echo "Calculated: NT_ini=$NT_INI | NT_total=$NT_TOTAL | chunk_size=$CHUNK_SIZE"
    echo "=========================================================="

    uv run python main.py \
        --scenario impact \
        --scheme inertial \
        --stokes 100.0 \
        --shape_type axisymmetric \
        --aspect_ratio 1.0 \
        --L 4.0 \
        --max_iter 1000 \
        --mass 1.570796 \
        --tolerance 1e-7 \
        --n 2.0 \
        --N 512 \
        --dt "$DT" \
        --NT_ini "$NT_INI" \
        --NT_total "$NT_TOTAL" \
        --chunk_size "$CHUNK_SIZE" \
        --base_dir "$SCRATCH_DIR/results/dt_$DT"
done
