#!/bin/bash
# Tolerance-limit study: re-solves one recorded time step of a finished
# two-lane run at a ladder of CG tolerances (scripts/tolerance_study.py).
#SBATCH --job-name=tol_study
#SBATCH --partition=b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/tol_%j.out

# Exit on error
set -e

# Shared cluster/JAX setup (submit from the repo root)
source "${SLURM_SUBMIT_DIR:-.}/examples/common.sh"
RUN_DIR="${RUN_DIR:-$SCRATCH_DIR/results/impact/run_a3228c}"
OUT_CSV="${OUT_CSV:-${RUN_DIR}/tolerance_study.csv}"

uv run python scripts/tolerance_study.py \
    --run_dir "$RUN_DIR" \
    --snapshot auto \
    --out "$OUT_CSV"
