#!/bin/bash
#SBATCH --job-name=ehl_timing
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=benchmarks/timing_scale_%j.out

module purge
cd "${SLURM_SUBMIT_DIR:-.}"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORM_NAME=cuda
export JAX_ENABLE_X64="True"
export PYTHONUNBUFFERED=1

N_VALUES=(128 256 512 1024 2048)
NT_TOTAL=100
CHUNK_SIZE=10
NUM_OPT_STEPS=1

echo "| N | Fwd Compile (s) | Fwd Run (s) | Opt Compile (s) | Opt Run (s) |"
echo "|---|---|---|---|---|"

for N in "${N_VALUES[@]}"; do
    
    # 1. FORWARD SIMULATION
    /usr/bin/time -f "%e" uv run python main.py \
        --scenario impact \
        --scheme inertial \
        --stokes 1000.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N "$N" \
        --NT_ini 2 \
        --NT_total "$NT_TOTAL" \
        --base_dir $SCRATCH_DIR/results \
        --chunk_size "$CHUNK_SIZE" \
        > fwd_${N}.log 2> fwd_time_${N}.log
    
    FWD_TOTAL=$(cat fwd_time_${N}.log)
    FWD_RUN=$(grep "Physics engine execution completed in" fwd_${N}.log | awk '{print $6}')
    FWD_COMPILE=$(awk "BEGIN {print $FWD_TOTAL - $FWD_RUN}")

    # 2. INVERSE DESIGN
    /usr/bin/time -f "%e" uv run python benchmarks/benchmark_opt.py \
        --scenario impact \
        --scheme inertial \
        --stokes 1000.0 \
        --shape_type axisymmetric \
        --dt 0.001 \
        --L 4.0 \
        --N "$N" \
        --NT_ini 2 \
        --NT_total "$NT_TOTAL" \
        --base_dir $SCRATCH_DIR/results \
        --chunk_size "$CHUNK_SIZE" \
        --num_steps "$NUM_OPT_STEPS" \
        > opt_${N}.log 2> opt_time_${N}.log
    
    OPT_TOTAL=$(cat opt_time_${N}.log)
    OPT_RUN=$(grep "Step 000" opt_${N}.log | awk -F'Time: ' '{print $2}' | tr -d 's')
    OPT_COMPILE=$(awk "BEGIN {print $OPT_TOTAL - $OPT_RUN}")

    printf "| %d | %.2f | %.2f | %.2f | %.2f |\n" \
        "$N" "$FWD_COMPILE" "$FWD_RUN" "$OPT_COMPILE" "$OPT_RUN"

    rm fwd_${N}.log fwd_time_${N}.log opt_${N}.log opt_time_${N}.log
done