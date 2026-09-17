# jax-ehl-3d

A 2D Elastohydrodynamic Lubrication (EHL) solver built with JAX, optimized for high-performance computing clusters. It couples the Reynolds equation with elastic deformation using FFT-based Boussinesq integrals and solves the semi-implicit system using a matrix-free conjugate gradient algorithm with a geometric-multigrid weighted-Jacobi preconditioner.

## Technical Architecture
* **Core:** JAX (XLA compiled)
* **Solver:** Matrix-free Conjugate Gradient (`jax.scipy.sparse.linalg.cg`)
* **Coupling:** Finite volume lubrication + FFT-based elastic kernels
* **Precision:** 64-bit floating point (`FP64`)
* **Environment Management:** `uv`

## Prerequisites
* Python `3.12.*`
* JAX `>=0.4.38` (CUDA 12)
* HPC Cluster with NVIDIA GPUs (H100 recommended; avoid L40s due to severe FP64 hardware throttling).

## Installation

Dependency management is handled entirely by `uv`. Do not load system CUDA modules to avoid `LD_LIBRARY_PATH` collisions.


```bash
git clone
uv sync
```

## Execution 

```bash
sbatch examples/submit_kuma.sh
```

## Visualization

```bash
uv run python src/utils/viz.py
```

