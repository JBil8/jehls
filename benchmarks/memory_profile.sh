#!/bin/bash
#SBATCH --job-name=ehl_mem_scale
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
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

# Cases share the same few-steps flags so the peak VRAM columns are directly
# comparable. LOAD_CONTROL is not swept: since the implicit rigid-body update,
# INERTIAL also solves two CG lanes per step, so both schemes share the same
# program memory shape (and benchmark_memory_ad.py hardcodes the impact
# objective regardless of --scenario, so a scheme sweep would only duplicate).
#   impact_fwd      : forward-only inertial impact through main.py (real fwd
#                     peak: init phase + recorder + chunk program)
#   opt_impact      : inverse design, fwd+grad in ONE process (realistic
#                     cumulative optimize.py peak); N <= 2048 because the
#                     compile time of the unrolled AD program becomes
#                     prohibitive at the top end
#   mem_ad fwd/grad : program-level XLA temp/args/out (deterministic buffer
#                     assignment, no ~640 MiB CUDA-context floor) plus the
#                     nvidia-smi peak, one part per process for a clean
#                     device peak
#   mem_ad_chunk_cal: chunk-size calibration (see the comment at its section)

FRONT_N=(128 256 512 1024 2048 4096)
OPT_N=(128 256 512 1024 2048)
CAL_N=1024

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

# Chunk-size calibration for the AD program. The loss wraps one chunk in
# jax.checkpoint inside a scan over num_chunks = NT_total // chunk_size
# (optimization/loss.py), so the grad program's XLA temp follows
#     temp(cs; NT) = C0 + C1*(NT/cs) + C2*cs
# with C1 = checkpointed carry per chunk (state size) and C2 = one-chunk
# recompute-VJP workspace per step. Minimizing gives cs* = sqrt(C1*NT/C2):
# the optimum grows only as sqrt(NT_total), and runtime/compile are
# cs-independent (total recompute work is one extra forward pass either way),
# so chunk size is a pure memory knob. Both C1 and C2 scale as N^2, hence cs*
# is grid-independent. The three-point fit absorbs the cs-independent offset
# C0 (fixed workspace + output cotangents); the fwd temp is cs-insensitive
# (scan compiles to a while loop; checkpoint residuals are only materialized
# under grad), so only the grad part is measured.
for cs in 10 25 100; do
    LOG="$sweep_dir/mem_ad_chunk_${cs}.log"
    printf "mem_ad_chunk_cal | cs=%s | %s\n" "$cs" "$(measure_one_logged "$LOG" uv run python benchmarks/benchmark_memory_ad.py \
        --scenario impact \
        --scheme inertial \
        --stokes 1000.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N $CAL_N \
        --NT_ini 2 \
        --NT_total 100 \
        --base_dir $SCRATCH_DIR/results \
        --chunk_size $cs \
        --part grad)"
done

# Fit temp(cs) = C0 + C1*(NT/cs) + C2*cs through the three calibration points
# and print the analytic optimum cs*(NT) next to the current production chunk
# sizes (tribology: NT=1500/cs=50, impact: NT=5000/cs=100).
uv run python - <<'PY'
import re
import sys
from pathlib import Path

import numpy as np

POINTS = [(10, "mem_ad_chunk_10.log"), (25, "mem_ad_chunk_25.log"), (100, "mem_ad_chunk_100.log")]
PATTERN = re.compile(r"^\s*grad\s+\|\s*([0-9.]+)\s+\|.*\(post-compile\)", re.MULTILINE)
PROD = {1500: 50, 5000: 100}

rows, temps = [], []
for cs, name in POINTS:
    path = Path(name)
    if not path.is_file():
        sys.exit(f"chunk calibration: {name} missing (did its run crash?)")
    match = PATTERN.search(path.read_text())
    if match is None:
        sys.exit(f"chunk calibration: no grad XLA temp found in {name}")
    rows.append([100.0 / cs, float(cs), 1.0])
    temps.append(float(match.group(1)))

c1, c2, c0 = np.linalg.solve(np.array(rows), np.array(temps))
print("chunk calibration (grad XLA temp):")
print(f"  C0 = {c0:8.1f} MiB      (fixed workspace)")
print(f"  C1 = {c1:8.2f} MiB/chunk (checkpointed carry)")
print(f"  C2 = {c2:8.3f} MiB/step  (one-chunk recompute)")
if c1 <= 0 or c2 <= 0:
    sys.exit("chunk calibration: degenerate fit — model invalid at this scale")

def temp(cs_, nt_):
    return c0 + c1 * nt_ / cs_ + c2 * cs_

print("  optimal chunk size cs* = sqrt(C1*NT/C2), rounded to a divisor of NT:")
for nt, prod in PROD.items():
    cs = int(round((c1 * nt / c2) ** 0.5))
    cs = min(max(cs, 1), nt)
    near = sorted((d for d in range(1, nt + 1) if nt % d == 0), key=lambda d: abs(d - cs))[:2]
    print(
        f"  NT={nt}: cs* ~ {cs} (nearby divisors: {', '.join(str(d) for d in sorted(near))})"
        f" -> ~{temp(cs, nt):.0f} MiB | current cs={prod} -> ~{temp(prod, nt):.0f} MiB"
    )
PY

set -e
rm -f "$sweep_dir/.peak_log"
