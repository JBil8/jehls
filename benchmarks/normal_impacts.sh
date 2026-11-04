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

# This will complete instantly because you already ran it on the login node.
#uv sync

SCRATCH_DIR="/scratch/$USER/jax_ehl_3d"

stokes_list=(100.0 1000.0)
n_list=(2.0 4.0)

for stokes in "${stokes_list[@]}"; do
    for n in "${n_list[@]}"; do
        echo "Running simulation with stokes = $stokes and n = $n"
        # Execute Simulation
        uv run python main.py \
            --scenario impact \
            --scheme inertial \
            --stokes $stokes \
            --shape_type axisymmetric \
            --aspect_ratio 1.0 \
            --dt 0.001 \
            --L 4.0 \
            --N 1024 \
            --n $n \
            --NT_ini 100 \
            --NT_total 5000 \
            --chunk_size 50 \
            --max_iter 100 \
            --mass 1.570796 \
            --tolerance 1e-7 \
            --base_dir $SCRATCH_DIR/results
    done
done