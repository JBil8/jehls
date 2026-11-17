#!/bin/bash
#SBATCH --job-name=ehl_dx
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=4:00:00
#SBATCH --output=logs/ehl_dx_%j.out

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

# Time step small enough that the temporal error does not dominate the
# spatial error at any grid of the sweep (see temporal convergence study).
DT=0.0005

# Step counts for the physical target times of the dt study (init ramp
# T_INI=0.1, main phase T_MAIN=2.0, 20-chunk snapshot schedule); dt is
# fixed, so these are plain constants.
NT_INI=200 # 0.1 / DT
NT_TOTAL=4000 # 2.0 / DT
CHUNK_SIZE=200 # NT_TOTAL / 20

# Grid refinement sweep, ascending: coarse points complete first, so a
# truncated job still leaves a plottable sweep; N=4096 is the reference.
N_VALUES=(64 128 256 512 1024 2048 4096)

# NOTE: a single base_dir for the whole sweep -- plot_convergence_deltax.py
# resolves every run via the param hash under {base_dir}/impact/run_<hash>.
BASE_DIR="$SCRATCH_DIR/results/dx_convergence"

echo "Sweep parameters: dt=$DT | NT_ini=$NT_INI | NT_total=$NT_TOTAL | chunk_size=$CHUNK_SIZE"

for N in "${N_VALUES[@]}"; do
    echo "=========================================================="
    echo "Starting run with N=$N"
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
        --N "$N" \
        --dt "$DT" \
        --NT_ini "$NT_INI" \
        --NT_total "$NT_TOTAL" \
        --chunk_size "$CHUNK_SIZE" \
        --count_iterations True \
        --base_dir "$BASE_DIR"
done
