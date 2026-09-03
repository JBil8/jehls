import time

import jax
import jax.numpy as jnp
import optax

from optimization.core import get_bounded_params


def run_single_seed_optimization(loss_fn, bounds, num_steps=30, lr=0.05):
    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    # Initialize at the mathematical center of the bounds (raw value 0.1)
    opt_vars = {k: jnp.array(0.1) for k in bounds.keys()}

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(opt_vars)

    print("--- Triggering JIT Compilation ---")
    _ = grad_fn(opt_vars)
    jax.block_until_ready(_)

    print("\n--- Starting Single-Seed Optimization ---")
    for step in range(num_steps):
        t0 = time.time()

        loss, grads = grad_fn(opt_vars)

        updates, opt_state = optimizer.update(grads, opt_state)
        opt_vars = optax.apply_updates(opt_vars, updates)

        # Force Python to wait for the GPU to finish the step
        jax.block_until_ready(opt_vars)
        t1 = time.time()

        phys_params = get_bounded_params(opt_vars, bounds)
        param_str = ", ".join([f"{k}: {v:.4f}" for k, v in phys_params.items()])

        print(
            f"Step {step:03d} | Objective: {loss:.5f} | "
            f"{param_str} | Time: {t1 - t0:.2f}s"
        )

    return opt_vars, loss
