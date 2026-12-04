# Quick start

## A first CPU run

```bash
uv run python main.py \
    --scenario impact \
    --N 128 \
    --NT_ini 10 \
    --NT_total 50 \
    --chunk_size 10 \
    --base_dir results
```

Every run writes to a content-addressed directory:

```text
results/<scenario>/run_<hash>/
├── data.h5      # grids, scalars and run provenance
├── config.txt   # effective CLI values
├── run.out      # stdout
└── run.err      # stderr
```

The run-directory hash is an identifier, not a full config fingerprint. The
simulation refuses to reuse an existing run directory unless `--overwrite` is
passed, so results are never truncated silently. Pass `--overwrite` only when
you intend to replace the previous run.

Inspect the full CLI (generated from the config dataclasses):

```bash
uv run python main.py --help
```

## Reading the output

```python
import h5py

with h5py.File("results/impact/run_XXXXXXXX/data.h5") as f:
    print(f["time"][:])        # scalar timeline
    print(f["h_minimum"][:])   # minimum gap per step
    print(f["p_snapshots"].shape)  # (n_snapshots, N, N)
```

See {doc}`user_guide/output_format` for the complete dataset list and the
provenance attributes.

## Visualisation

The visualizer resolves a run directory from the same hashed arguments as the
simulation, so pass the arguments that identify that run:

```bash
uv run python src/utils/viz.py \
    --scenario impact \
    --N 128 \
    --NT_ini 10 \
    --NT_total 50 \
    --chunk_size 10 \
    --base_dir results
```

Snapshot-to-scalar alignment also requires the same `chunk_size` and
`grid_save_interval`; the run hash does not include those values. See
`examples/viz_sbatch.sh` for a full invocation.

## Where to go next

- {doc}`user_guide/scenarios` — scenarios, schemes and startup ramps.
- {doc}`user_guide/cli` — every flag and the run-identity rules.
- {doc}`theory/formulation` — the dimensionless model and the two-lane solve.
- {doc}`user_guide/hpc` — Slurm templates and GPU notes.
