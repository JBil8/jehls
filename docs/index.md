# JEHLS

A 2D-surface (3D geometry) elastohydrodynamic lubrication (EHL) solver built
with JAX and targeted at high-performance computing clusters. It couples the
Reynolds equation with elastic deformation through FFT-based Boussinesq
integrals and solves the semi-implicit system matrix-free with a
geometric-multigrid-preconditioned conjugate gradient.

The formulation follows the dimensionless EHL model of Bilotto et al. (2026);
all variables are dimensionless unless stated otherwise.

```{toctree}
:maxdepth: 2
:caption: Getting started

installation
quickstart
```

```{toctree}
:maxdepth: 2
:caption: User guide

user_guide/scenarios
user_guide/cli
user_guide/output_format
user_guide/inverse_design
user_guide/hpc
```

```{toctree}
:maxdepth: 2
:caption: Theory

theory/formulation
theory/discretization
```

```{toctree}
:maxdepth: 2
:caption: Design notes

design/architecture
design/gotchas
```

```{toctree}
:maxdepth: 2
:caption: API reference

api/config
api/solvers
api/physics
api/geometry
api/utils
api/optimization
```

```{toctree}
:maxdepth: 2
:caption: Development

development
```

## At a glance

| Entry point | Purpose |
| --- | --- |
| `main.py` | Forward simulation: CLI → initialization → chunked loop → `data.h5` |
| `optimize.py` | Inverse design: gradients through the full simulation via MLflow |
| `src/utils/viz.py` | Resolve a run directory from hashed arguments and plot it |

## Citation

If you use this software, cite the metadata in `CITATION.cff`. Some simulation
data behind the manuscript is archived at
[doi:10.5281/zenodo.24936005](https://doi.org/10.5281/zenodo.24936005).
