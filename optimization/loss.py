"""Differentiable loss wrapper around the full simulation.

:func:`create_loss_function` builds an end-to-end objective: bounded design
parameters -> config injection -> initialization -> chunked time stepping ->
metric reduction. The whole unrolled trajectory is differentiated with
reverse-mode AD, relying on ``jax.checkpoint`` and the implicit-difference
rule of the stock CG solve.
"""

import jax

from optimization.bounds import get_bounded_params
from src.physics.elasticity import precompute_elastic_kernels
from src.physics.engine import make_chunk_step
from src.physics.initialization import get_initialization_arrays
from src.solvers.linear import build_dense_elastic_matrix, get_multigrid_levels
from src.state import create_initial_state


def create_loss_function(
    X,
    Y,
    static_shape,
    k_fft,
    base_phys_cfg,
    base_grid_cfg,
    base_sim_cfg,
    base_pattern_cfg,
    base_shape_cfg,
    bounds_dict,
    injection_fn,
    objective_fns,
):
    """Build the end-to-end differentiable loss.

    Args:
        X: Meshgrid X coordinates.
        Y: Meshgrid Y coordinates.
        static_shape: Static topography, shape ``(N, N)``.
        k_fft: Elastic FFT kernel on the fine grid.
        base_phys_cfg: Physics configuration before design injection.
        base_grid_cfg: Grid configuration before design injection.
        base_sim_cfg: Simulation configuration before design injection.
        base_pattern_cfg: Pattern configuration before design injection.
        base_shape_cfg: Shape configuration before design injection.
        bounds_dict: Parameter bounds for the design variables.
        injection_fn: Callable mapping bounded parameters and the base
            configs to the five effective configs.
        objective_fns: ``(init_metric, update_metric, finalize_metric)``
            triple reducing the per-step history to a scalar objective.

    Returns:
        ``loss_fn(raw_vars) -> (loss, full_history)``.
    """
    init_metric, update_metric, finalize_metric = objective_fns

    def loss_fn(raw_vars):
        bounded_params = get_bounded_params(raw_vars, bounds_dict)

        phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg = injection_fn(
            bounded_params,
            base_phys_cfg,
            base_grid_cfg,
            base_sim_cfg,
            base_pattern_cfg,
            base_shape_cfg,
        )

        # Re-evaluate initialization inside the graph using the dynamically
        # adjusted sim_cfg
        time_ini, beta_ini, load_ini, d_ini, v_ini, x_shift_ini = (
            get_initialization_arrays(sim_cfg, phys_cfg, shape_cfg)
        )

        state = create_initial_state(
            grid_cfg,
            static_shape,
            d_init=d_ini[-1],
            v_init=v_ini[-1],
            t_init=time_ini[-1],
        )

        state = state.replace(x_shift=x_shift_ini[-1])

        # Step-invariant preconditioner data, built once per loss evaluation
        multigrid_levels = get_multigrid_levels(grid_cfg)
        n_coarsest = grid_cfg.N // (2 ** (multigrid_levels - 1))
        k_fft_coarsest = precompute_elastic_kernels(
            n_coarsest, grid_cfg.dx * (2 ** (multigrid_levels - 1))
        )
        dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, n_coarsest)

        chunk_step_fn = make_chunk_step(pattern_cfg, phys_cfg, grid_cfg, sim_cfg)

        num_chunks = sim_cfg.NT_total // sim_cfg.chunk_size

        @jax.checkpoint
        def loop_body(carry, _):
            curr_state, curr_metric = carry
            next_state, history = chunk_step_fn(
                curr_state,
                X,
                Y,
                static_shape,
                k_fft,
                dense_elastic_matrix,
            )
            next_metric = update_metric(curr_metric, history)
            return (next_state, next_metric), history

        init_carry = (state, init_metric())
        final_carry, full_history = jax.lax.scan(
            loop_body, init_carry, None, length=num_chunks
        )

        _, final_metric = final_carry

        return finalize_metric(final_metric), full_history

    return loss_fn
