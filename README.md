![JEHLS logo](docs/_static/logo.png)

# JEHLS

[![CI](https://github.com/JBil8/jehls/actions/workflows/ci.yml/badge.svg)](https://github.com/JBil8/jehls/actions/workflows/ci.yml)
[![Docs](https://github.com/JBil8/jehls/actions/workflows/docs.yml/badge.svg)](https://JBil8.github.io/jehls/)

A 2D-surface (3D geometry) Elastohydrodynamic Lubrication (EHL) solver built
with JAX and targeted at high-performance computing clusters. It couples the
Reynolds equation with elastic deformation through FFT-based Boussinesq
integrals and solves the semi-implicit system matrix-free with a
geometric-multigrid-preconditioned conjugate gradient.

The formulation follows the dimensionless EHL model of Bilotto et al. (2026),
*A matrix-free differentiable framework for soft elastohydrodynamic
lubrication*; all variables are dimensionless unless stated otherwise.

## Documentation

Docs and the API reference live in `docs/` and are built with
Sphinx (furo theme, autodoc from the Google-style docstrings). Build them
locally with:

```bash
uv sync --group docs
uv run sphinx-build -W -b html docs docs/_build/html
```

The published documentation lives at <https://JBil8.github.io/jehls/>. GitHub
Actions rebuilds and deploys it on every push to `main` and on each `v*` tag,
and builds it (without deploying) on every pull request. Start reading at
`docs/index.md`.

### Lean formalization (optional)

The [`Lean/`](Lean/README.md) directory contains a separate, pinned Lean 4 +
Mathlib companion to Appendix C of the manuscript (`arXiv:2612.11544`). It
machine-checks the conditional energy stability of the normal-impact EHL scheme
for the INERTIAL regime with no sliding, no thermal source, time-independent
surface geometry, and positive face gaps, under the paper's stated assumptions.
Lean is not required to install, run, or extend JEHLS and is not part of the
Python test suite. See [`Lean/README.md`](Lean/README.md) for the scope,
toolchain pin, and verification instructions.

## Requirements

- Linux x86_64, Python 3.12.
- [uv](https://docs.astral.sh/uv/) for environment management.
- CPU-only is sufficient for the test suite and small cases.
- Production runs require an NVIDIA GPU: an H100 is recommended. Avoid L40s,
  which throttle FP64 heavily.

The tested environment is pinned in `uv.lock`; that file is the source of
truth for reproducible runs.

## Installation

```bash
git clone https://github.com/JBil8/jehls.git
cd jehls
uv sync                  # CPU-only environment (tests, small runs)
uv sync --extra cuda12   # CUDA 12 JAX wheels
```

JEHLS is an application, not a pip-installable package: clone the repository,
create the environment with `uv sync`, and run the entry points with `uv run`
(for reproducible runs use `uv sync --locked`).

Do not load system CUDA modules when using the `cuda12` extra; `LD_LIBRARY_PATH`
collisions break the bundled wheels.

The GitHub repository is the canonical public source: report bugs and open pull
requests at <https://github.com/JBil8/jehls/issues>.

## Quick start (CPU)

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

## HPC runs

`examples/*.sh` are EPFL cluster templates (Slurm partitions, `/scratch`, GPU
types). Shared environment setup lives in `examples/common.sh`; per-job
resources stay in each script's `#SBATCH` header. Adapt the headers and
`SCRATCH_DIR` to your site, and create `logs/` before submitting:

```bash
mkdir -p logs
sbatch examples/submit_kuma.sh
```

Submit from the repository root because Slurm spools the batch script and the
examples source `examples/common.sh` from there. The common setup disables JAX
preallocation, forces FP64, and `module purge`s to avoid CUDA library
collisions. Keep those settings unless you know your environment needs
otherwise.

## Inverse design

```bash
uv run python optimize.py --scenario tribology --N 512
```

`--scenario` is required; `--design` and `--objective` fall back to the recorded
per-scenario defaults (`optimization/api.py`). See
`examples/submit_optimization_*.sh` for full production settings. Metrics and
per-step histories are logged to MLflow (experiment `inverse_design`). By
default MLflow uses the current directory; set `MLFLOW_TRACKING_URI` to redirect
it.

## Visualization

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

See `examples/viz_sbatch.sh` for a full invocation. Snapshot-to-scalar alignment
also requires the same `chunk_size` and `grid_save_interval`; the run hash does
not include those values.

## Scenarios and schemes

| Scenario | Purpose |
| --- | --- |
| `impact` | Normal/oblique approach, rebound and restitution |
| `tribology` | Load-controlled sliding contact with optional topography |
| `leidenfrost` | Thermal/levitation variant |
| `adhesion` | Pull-off/adhesion force curves |
| `steady_sliding` | Steady-state indentation and sliding |

Schemes: `inertial`, `load_control`, `prescribed`. Additional options such as
cavitation, fractal roughness, sliding patterns and the Zernike slider design
are exposed by the CLI.

## Output data

`data.h5` contains:

- `x_grid`: cell-centre coordinates.
- 1D scalar arrays: `time`, `D`, `V`, `Force`, `Fx`, `Fy`, `h_central`,
  `h_minimum`, `residual`, `x_shift`, `n_iter_p0`, `n_iter_pV`, `converged`.
  The iteration counters are `-1` unless `--count_iterations True` is used.
- `p_snapshots`, `h_snapshots`: grids of shape `(n_snapshots, N, N)`.
- Config attributes prefixed `grid_`, `phys_`, `shape_`, `pattern_`, `sim_`.
- Provenance attributes: `schema_version`, `created_utc`, `python_version`,
  `jax_version`, `numpy_version`, `jax_backend`, `device_kind`, `git_sha`,
  `git_dirty`, `uv_lock_sha256`.

## Reproducibility

- `uv.lock` pins the full environment; use it for production runs.
- Fixed seeds are used for stochastic roughness; non-default seeds are part of
  the run identity.
- The git commit, dirty state and lockfile hash are stored in every `data.h5`.
- Bitwise reproducibility across different hardware/driver stacks is not
  guaranteed; pin the JAX/XLA version and GPU type when exact agreement matters.

## Data and citation

Some simulation data behind the manuscript is archived at
[doi:10.5281/zenodo.24936005](https://doi.org/10.5281/zenodo.24936005). The
record ships `manifest.csv`, which lists every file with its checksum, the
physical and numerical parameters of the corresponding run, and the command
line that regenerates it.

If you use this software, please cite the manuscript and the metadata in
`CITATION.cff`.

## Development

```bash
git config core.hooksPath .githooks   # one-time per clone: enable the tracked hooks
./ci/checks.sh                        # lint, format, typecheck, fast test suite
./ci/checks.sh --docs                 # the above, plus the strict Sphinx build
uv run pytest -m slow                 # slow float64 FFT tests (excluded by default)
```

`ci/checks.sh` is the single source of truth for the checks: CI does not
duplicate the commands, so a green local run means a green pipeline. It pins the
environment CPU-only like the runners, and re-syncs `.venv` with
`uv sync --locked --group dev` (which drops the `cuda12` extra — restore it with
`uv sync --extra cuda12` before running on a GPU).

Do not run `pre-commit install`; the tracked `.githooks/pre-commit` already
covers lint, formatting and repository hygiene, and `.githooks/pre-push` refuses
to push anything but `main` and `v*` tags to the public remote (see
`docs/development.md`).

Contributions are welcome as pull requests against `main` on GitHub: CI and the
docs build run on every pull request, and merged changes are synchronised back
to the authors' private development remote.

## License

JEHLS is free software: you can redistribute it and/or modify it under the
terms of the GNU Affero General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version. See [LICENSE](LICENSE) for the full text.
