from dataclasses import replace

import jax
import jax.numpy as jnp

from config import PatternType
from optimization.bounds import get_bounded_params
from src.physics.engine import make_chunk_step
from src.physics.initialization import get_initialization_arrays
from src.state import create_initial_state


# 1. ADD shape_cfg TO THE ARGUMENTS HERE
def create_loss_function(
    X, Y, static_shape, K_fft, phys_cfg, grid_cfg, sim_cfg, base_pattern_cfg, shape_cfg
):
    """
    Returns a JIT-compiled function that takes optimizer variables,
    runs the full impact simulation, and returns the maximum rebound velocity.
    """

    # 2. PASS shape_cfg INSTEAD OF None
    Time_ini, Beta_ini, Load_ini, D_ini, V_ini = get_initialization_arrays(
        sim_cfg, phys_cfg, shape_cfg, scenario="impact"
    )

    def loss_fn(opt_vars):
        # 1. Decode physical parameters
        params = get_bounded_params(opt_vars)

        # 2. Inject parameters into the PatternConfig
        pattern_cfg = replace(
            base_pattern_cfg,
            enable=True,
            pattern_type=PatternType.WAVY_RIDGE,
            amplitude=params["amplitude"],
            wavelength=params["wavelength"],
            phase_shift=params["phase_shift"],
        )

        # 3. Initialize simulation state
        state = create_initial_state(
            grid_cfg,
            static_shape,
            D_init=D_ini[-1],
            V_init=V_ini[-1],
            t_init=Time_ini[-1],
        )

        # 4. Build the step function
        chunk_step_fn = make_chunk_step(
            X, Y, static_shape, pattern_cfg, K_fft, phys_cfg, grid_cfg, sim_cfg
        )

        # 5. Run the main simulation loop completely inside JAX
        num_chunks = sim_cfg.NT_total // sim_cfg.chunk_size

        def loop_body(carry, _):
            curr_state, max_v = carry
            next_state, history = chunk_step_fn(curr_state)

            # Extract velocity history (index 3 based on your engine.py return tuple)
            V_history = history[1]

            # Update the maximum rebound velocity observed so far
            new_max_v = jnp.maximum(max_v, jnp.max(V_history))

            return (next_state, new_max_v), None

        # We start tracking max_v at a highly negative number
        init_carry = (state, -10.0)
        final_carry, _ = jax.lax.scan(loop_body, init_carry, None, length=num_chunks)

        final_state, max_rebound_velocity = final_carry

        return max_rebound_velocity

    return loss_fn
