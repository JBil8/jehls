# jax-ehl-3d

A 2D Elastohydrodynamic Lubrication (EHL) solver built with JAX, optimized for high-performance computing clusters. It couples the Reynolds equation with elastic deformation using FFT-based Boussinesq integrals and solves the semi-implicit system using a matrix-free conjugate gradient algorithm with a geometric-multigrid weighted-Jacobi preconditioner.

## Technical Architecture
* **Core:** JAX (XLA compiled)
* **Solver:** Matrix-free Conjugate Gradient (`jax.scipy.sparse.linalg.cg`)
* **Coupling:** Finite volume lubrication + real-FFT (rfft2) elastic kernels
* **Precision:** 64-bit floating point (`FP64`)
* **Inverse design:** gradient training through the full simulation (implicit-diff CG + double `jax.checkpoint`)
* **Environment Management:** `uv`

## Prerequisites
* Python `3.12.*`
* JAX `>=0.4.38`
* HPC Cluster with NVIDIA GPUs (H100 recommended; avoid L40s due to severe FP64 hardware throttling) for production runs.

## Installation

Dependency management is handled entirely by `uv`. Do not load system CUDA modules to avoid `LD_LIBRARY_PATH` collisions.

`uv sync` installs a CPU-only environment (enough to run the test suite). For GPU-accelerated runs, add the `cuda12` extra:

```bash
git clone
uv sync --extra cuda12
```

## Execution 

```bash
sbatch examples/submit_kuma.sh          # forward simulation (h100)
sbatch examples/submit_optimization.sh  # inverse design (b200)
```

## Development

```bash
uv run pre-commit install   # ruff lint+format on every commit
uv run pyright              # static type checking (config in pyproject.toml)
uv run pytest               # test suite (slow-marker tests excluded by default)
```

## Visualization

```bash
uv run python src/utils/viz.py
```

## Inverse Design

```bash
uv run python optimize.py
```

Metrics and per-step chunk histories are logged to MLflow (experiment `inverse_design`). The unrolled simulation and backward pass form one XLA program, so compile time — not VRAM — sets the practical N/NT limits.

## Memory Profiling

```bash
sbatch benchmarks/memory_profile.sh
```

Three labeled sweeps (forward-only impact, load-control tribology, one-step inverse design) sharing time/chunk flags, reporting peak VRAM per grid size.

