#!/bin/bash
#SBATCH --job-name=ehl_mem_scale
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=benchmarks/mem_scale_%j.out

module purge

# Pin the job CWD to the repo root so this works from any submission directory
cd "$(dirname "$0")/.."

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export JAX_PLATFORM_NAME=cuda
export JAX_ENABLE_X64="True"
export PYTHONUNBUFFERED=1

sweep_dir=$(pwd)

# Peak VRAM of one isolated run: launches the command with a background
# nvidia-smi logger (100 ms polls) and prints the observed peak MiB, or
# "CRASH (Likely OOM)" if the command failed.
measure_one() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        -lms 100 > "$sweep_dir/.peak_log" &
    local SMI_PID=$!
    "$@" > /dev/null 2>&1
    local STATUS=$?
    kill $SMI_PID 2>/dev/null
    wait $SMI_PID 2>/dev/null || true
    if [ $STATUS -ne 0 ]; then
        echo "CRASH (Likely OOM)"
    else
        sort -nr "$sweep_dir/.peak_log" | head -n 1
    fi
}

# Cases share the same few-steps / chunk_size flags so the peak VRAM columns
# are directly comparable:
#   impact_fwd  : forward-only inertial impact
#   tribo_pc_fwd: forward-only load-control tribology with predictor-corrector
#   opt_impact  : one-step inverse design for impact (whole loss+grad program);
#                 restricted to N <= 2048 because compile time of the unrolled
#                 AD program becomes prohibitive at the top end.

FRONT_N=(128 256 512 1024 2048 4096 8192)
OPT_N=(128 256 512 1024 2048)

set +e

echo "case | N | Peak VRAM (MiB)"
echo "---------------------------------"

for N in "${FRONT_N[@]}"; do
    printf "impact_fwd | %s | %s\n" "$N" "$(measure_one uv run python main.py \
        --scenario impact \
        --scheme inertial \
        --stokes 1000.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N $N \
        --NT_ini 2 \
        --NT_total 100 \
        --chunk_size 50)"
done

for N in "${FRONT_N[@]}"; do
    printf "tribo_pc_fwd | %s | %s\n" "$N" "$(measure_one uv run python main.py \
        --scenario tribology \
        --scheme load_control \
        --stokes 1.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N $N \
        --NT_ini 2 \
        --NT_total 100 \
        --beta_sliding 1.0 \
        --target_load 2.09 \
        --use_pc True \
        --chunk_size 50)"
done

for N in "${OPT_N[@]}"; do
    printf "opt_impact | %s | %s\n" "$N" "$(measure_one uv run python benchmarks/benchmark_opt.py \
        --scenario impact \
        --scheme inertial \
        --stokes 1000.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N $N \
        --NT_ini 2 \
        --NT_total 100 \
        --chunk_size 50)"
done

set -e
rm -f "$sweep_dir/.peak_log"
