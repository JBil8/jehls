# HPC runs

`examples/*.sh` are EPFL cluster templates (Slurm partitions, `/scratch`, GPU
types). Shared environment setup lives in `examples/common.sh`; per-job
resources stay in each script's `#SBATCH` header. Adapt the headers and
`SCRATCH_DIR` to your site, and create `logs/` before submitting:

```bash
mkdir -p logs
sbatch examples/submit_kuma.sh          # simulation, H100
sbatch examples/submit_optimization.sh  # inverse design, B200
sbatch examples/viz_sbatch.sh           # post-processing
```

Submit from the repository root. Slurm spools the batch script, so `$0` and
`$(dirname "$0")` point at `/var/spool/slurmd/...`, never the repository copy;
the examples source `examples/common.sh` relative to the submit directory and
the jobs `cd` to `$SLURM_SUBMIT_DIR`.

## Environment

`examples/common.sh` performs the setup once per job:

```bash
module purge                          # do NOT load system CUDA modules
export JAX_PLATFORM_NAME=cuda
export JAX_ENABLE_X64=True
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NCCL_P2P_DISABLE=1
```

Loading system CUDA modules causes `LD_LIBRARY_PATH` collisions with the
bundled `jax[cuda12]` wheels. Keep the `module purge`.

## GPU notes

- An H100 is recommended. Avoid L40s: they throttle FP64 severely.
- JAX preallocates 75% of VRAM by default; the scripts disable it. For local
  one-off runs use `XLA_PYTHON_CLIENT_PREALLOCATE=false`, optionally with
  `XLA_PYTHON_CLIENT_ALLOCATOR=platform`.
- If a job dies with `cgroup OOM` in `run.err` and no Python traceback, the
  limit hit was host RAM (program lowering), not VRAM. The chunk loop keeps
  its large arrays as runtime arguments specifically to avoid this at
  `N=16384`.

## Cluster sizing

The dense coarsest-grid solve is the memory driver at large `N`:

| `N` | Coarsest grid | Typical level count |
|---|---|---|
| ≤ 1024 | 32 | 6 |
| 2048 | 64 | 6 |
| 4096 | 128 | 6 |
| ≥ 8192 | 128 | 7–8 |

At a coarsest grid of 128 the dense `A_dense` and its Cholesky factor are
about 4.3 GB on device and the factorisation is re-run every solve (the fluid
part changes with `h`). The elastic matrix itself is built once per run.

## Monitoring

- `run.out` / `run.err` in the run directory capture stdout and stderr.
- `h5py` streams scalars every 20 chunks, so a long run can be inspected
  while it is still going.
- `--profile True` writes TensorBoard traces (one sub-directory per snapshot)
  that `tensorboard --logdir <profile_dir>` can read.
