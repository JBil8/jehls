import os
import time
import typing
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import mlflow
import numpy as np
import optax

from optimization.bounds import get_bounded_params
from src.state import ChunkHistory


def run_single_seed_optimization(loss_fn, bounds, num_steps, lr, extra_params=None):
    """Runs the gradient-descent loop and logs to MLflow. num_steps and lr are
    always resolved by optimization.api, so they carry no defaults here."""
    # has_aux=True extracts the history tuple without differentiating it
    grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

    opt_vars = {k: jnp.array(0.0) for k in bounds.keys()}

    # hold lr for 30 steps, then decay toward 1% of its value over 50 steps
    scheduler = optax.exponential_decay(
        init_value=lr,
        transition_steps=50,
        decay_rate=0.01,
        transition_begin=30,
    )
    optimizer = optax.nadam(learning_rate=scheduler)
    opt_state = optimizer.init(opt_vars)

    # Compile without executing (step 0 is recomputed in the loop below)
    grad_fn.lower(opt_vars).compile()

    mlflow.set_experiment("inverse_design")
    with mlflow.start_run():
        mlflow.log_params({"lr": lr, "num_steps": num_steps})
        if extra_params:
            mlflow.log_params(extra_params)

        print("\n--- Starting Single-Seed Optimization ---")
        for step in range(num_steps):
            t0 = time.time()

            (loss, full_history), grads = grad_fn(opt_vars)

            updates, opt_state = optimizer.update(grads, opt_state)
            opt_vars = optax.apply_updates(opt_vars, updates)

            jax.block_until_ready(opt_vars)
            t1 = time.time()

            # flax's Params is a FrozenDict whose leaves pyright types as
            # ArrayTree; the optimizer state here is a flat name -> scalar map.
            phys_params = get_bounded_params(
                typing.cast(Mapping[str, jnp.ndarray], opt_vars), bounds
            )

            # Flatten (num_chunks, chunk_size) into a single time dimension
            # (NT_total). Resolved by name through the ChunkHistory field order
            # (also the positional NPZ array order).
            history_arrays = [np.asarray(h).flatten() for h in full_history]
            resid = dict(zip(ChunkHistory._fields, history_arrays, strict=True))[
                "residual"
            ]

            # Log metrics and gradients; resid_* is the relative residual of
            # the composite two-lane solve (tolerance = sim_cfg.tolerance)
            metrics_dict = {"loss": float(loss)}
            metrics_dict.update(
                {f"param_{k}": float(v) for k, v in phys_params.items()}
            )
            metrics_dict.update({f"grad_{k}": float(g) for k, g in grads.items()})
            metrics_dict["resid_max"] = float(np.max(resid))
            metrics_dict["resid_median"] = float(np.median(resid))
            mlflow.log_metrics(metrics_dict, step=step)

            # Dump stacked chunk histories to NPZ and log as artifact
            temp_file = f"step_{step:03d}_history.npz"
            np.savez(temp_file, *history_arrays)
            mlflow.log_artifact(temp_file)
            os.remove(temp_file)

            param_str = ", ".join([f"{k}: {v:.4f}" for k, v in phys_params.items()])
            print(
                f"Step {step:03d} | Loss: {loss:.5f} | {param_str}"
                f" | Time: {t1 - t0:.2f}s"
            )

    return opt_vars, loss
