# Inverse design

`optimize.py` differentiates through the full unrolled simulation and trains
a design.

```bash
uv run python optimize.py --scenario tribology --N 512
```

`--scenario` is required; `--design` and `--objective` fall back to the
recorded per-scenario defaults (`optimization/api.py`).

## Design spaces

| `--design` | Variables | Typical scenario |
|---|---|---|
| `chevron_texture` | Chevron pattern amplitude/geometry | `tribology` |
| `ring_defect` | Ring radius and amplitude | `impact` |
| `zernike_slider` | 12 Zernike coefficients on a slider pocket | `tribology` |

Each design provides `(bounds, injection_fn)`: bounds map unconstrained
variables to the feasible set (`optimization/bounds.py`), and the injection
function writes them into the config pytrees. Register a new design in
`DESIGN_REGISTRY`.

## Objectives

| `--objective` | Metric |
|---|---|
| `impact_restitution` | Restitution coefficient (maximise) |
| `tribology_friction` | Friction after a warm-up window (minimise) |

An objective is an `(init_metric, update_metric, finalize_metric)` triple
reducing the per-step history to a scalar; see
{func}`optimization.loss.create_loss_function`.

## Optimizer settings

| Flag | Meaning |
|---|---|
| `--num_steps` | Optimizer steps |
| `--lr` | Learning rate |
| `--warmup_chunks` | Chunks skipped before accumulating (`tribology_friction`) |
| `--maximize` | Negate the metric so it is maximised |
| `--initial_impact_velocity` | Reference velocity (`impact_restitution`) |

## Gradient mechanics

The loss runs the initialization, builds the step-invariant preconditioner
once per evaluation, and unrolls `NT_total // chunk_size` chunks under
`jax.checkpoint`. Gradients rely on:

- `jax.checkpoint` around the chunk step and the outer loss loop to bound
  memory;
- the stock `jax.scipy.sparse.linalg.cg`, whose implicit-difference rule is
  what makes the pressure solve differentiable.

`cg_diagnostic` (used by `--count_iterations`) has no implicit-diff VJP, so
inverse design rejects that flag.

## Logging

Metrics and per-step histories are logged to MLflow (experiment
`inverse_design`), with the local store in `mlruns/` and `mlflow.db` by
default. Set `MLFLOW_TRACKING_URI` to redirect it.

## Launchers

See `examples/submit_optimization_tribology.sh` (load control),
`examples/submit_optimization_impact.sh` (inertial) and
`examples/submit_optimization_zernike.sh` (load control + Zernike slider).
