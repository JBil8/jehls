#!/bin/bash
#SBATCH --job-name=ehl_mem_scale
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=benchmarks/mem_scale_%j.out

module purge

# Sbatch spools the batch script, so $0 does not point at the repo copy;
# restore the invocation directory (submit from the repo root)
cd "${SLURM_SUBMIT_DIR:-.}"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export JAX_PLATFORM_NAME=cuda
export JAX_ENABLE_X64="True"
export PYTHONUNBUFFERED=1

sweep_dir=$(pwd)
SCRATCH_DIR="/scratch/$USER/jax_ehl_3d"

# Peak VRAM of one isolated run: launches the command with a background
# nvidia-smi logger (100 ms polls) and prints the observed peak MiB, or
# "CRASH (Likely OOM)" followed by the command's last output lines if the
# command failed.
measure_one() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        -lms 100 > "$sweep_dir/.peak_log" &
    local SMI_PID=$!
    "$@" > "$sweep_dir/.last_run.log" 2>&1
    local STATUS=$?
    kill $SMI_PID 2>/dev/null
    wait $SMI_PID 2>/dev/null || true
    if [ $STATUS -ne 0 ]; then
        echo "CRASH (Likely OOM)"
        tail -n 15 "$sweep_dir/.last_run.log" | sed 's/^/    /'
    else
        awk 'NF && $1+0>m {m=$1+0} END {print m+0}' "$sweep_dir/.peak_log"
    fi
}

# Same as measure_one, but keeps the command's stdout as a benchmark log and
# appends only its summary rows (indented) after the peak line. Used for cases
# whose scripts print program-level XLA memory statistics.
measure_one_logged() {
    local LOG_FILE=$1
    shift
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        -lms 100 > "$sweep_dir/.peak_log" &
    local SMI_PID=$!
    "$@" > "$LOG_FILE" 2>&1
    local STATUS=$?
    kill $SMI_PID 2>/dev/null
    wait $SMI_PID 2>/dev/null || true
    if [ $STATUS -ne 0 ]; then
        echo "CRASH (Likely OOM)"
        tail -n 15 "$LOG_FILE" | sed 's/^/    /'
        return
    fi
    awk 'NF && $1+0>m {m=$1+0} END {print m+0}' "$sweep_dir/.peak_log"
    # Keep the sweep output terse: header + data rows only. The full log
    # (driver warnings included) stays in $LOG_FILE for inspection.
    grep -E '^(part \|| +(fwd|grad) \|)' "$LOG_FILE" | sed 's/^/    /'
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
        --base_dir $SCRATCH_DIR/results \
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
        --base_dir $SCRATCH_DIR/results \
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
        --base_dir $SCRATCH_DIR/results \
        --chunk_size 50)"
done

# Apples-to-apples program-level comparison: both executables are built by
# benchmark_memory_ad.py at matched flags, so the only difference between the
# two cases is the AD extension of the same loss program. Each part also
# prints XLA buffer assignment (temp/args/out MiB) below its nvidia-smi peak,
# which reports program memory without the ~640 MiB CUDA-context floor that
# compresses the raw ratios of the sweep above (program-level regime: the fwd
# XLA temp is a fraction of the nvidia-smi peak).
for N in "${OPT_N[@]}"; do
    LOG="$sweep_dir/mem_ad_impact_${N}_fwd.log"
    printf "mem_ad_impact_fwd | %s | %s\n" "$N" "$(measure_one_logged "$LOG" uv run python benchmarks/benchmark_memory_ad.py \
        --scenario impact \
        --scheme inertial \
        --stokes 1000.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N $N \
        --NT_ini 2 \
        --NT_total 100 \
        --base_dir $SCRATCH_DIR/results \
        --chunk_size 50 \
        --part fwd)"
done

for N in "${OPT_N[@]}"; do
    LOG="$sweep_dir/mem_ad_impact_${N}_grad.log"
    printf "mem_ad_impact_grad | %s | %s\n" "$N" "$(measure_one_logged "$LOG" uv run python benchmarks/benchmark_memory_ad.py \
        --scenario impact \
        --scheme inertial \
        --stokes 1000.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N $N \
        --NT_ini 2 \
        --NT_total 100 \
        --base_dir $SCRATCH_DIR/results \
        --chunk_size 50 \
        --part grad)"
done

# Program-level XLA temp at the top end: the poll-free, deterministic buffer
# assignment that settles whether the N=16384 OOM is a hard VRAM wall or
# workspace/allocator overhead (fwd only — the AD program's compile time is
# prohibitive at the top end).
for N in 8192 16384; do
    LOG="$sweep_dir/mem_ad_impact_${N}_fwd.log"
    printf "mem_ad_impact_fwd | %s | %s\n" "$N" "$(measure_one_logged "$LOG" uv run python benchmarks/benchmark_memory_ad.py \
        --scenario impact \
        --scheme inertial \
        --stokes 1000.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N $N \
        --NT_ini 2 \
        --NT_total 100 \
        --base_dir $SCRATCH_DIR/results \
        --chunk_size 50 \
        --part fwd)"
done

# Real optimization workload shape: load_control doubles the CG solves per
# step and use_pc doubles the solve passes, so this pair matches
# submit_optimization.sh's scheme rather than the impact sweep above.
for N in "${OPT_N[@]}"; do
    LOG="$sweep_dir/mem_ad_tribo_${N}_fwd.log"
    printf "mem_ad_tribo_fwd | %s | %s\n" "$N" "$(measure_one_logged "$LOG" uv run python benchmarks/benchmark_memory_ad.py \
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
        --base_dir $SCRATCH_DIR/results \
        --chunk_size 50 \
        --part fwd)"
done

for N in "${OPT_N[@]}"; do
    LOG="$sweep_dir/mem_ad_tribo_${N}_grad.log"
    printf "mem_ad_tribo_grad | %s | %s\n" "$N" "$(measure_one_logged "$LOG" uv run python benchmarks/benchmark_memory_ad.py \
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
        --base_dir $SCRATCH_DIR/results \
        --chunk_size 50 \
        --part grad)"
done

set -e
rm -f "$sweep_dir/.peak_log"
