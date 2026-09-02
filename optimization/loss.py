import jax

from optimization.core import get_bounded_params
from src.physics.engine import make_chunk_step
from src.physics.initialization import get_initialization_arrays
from src.state import create_initial_state


def create_loss_function(
    X,
    Y,
    static_shape,
    K_fft,
    base_phys_cfg,
    base_grid_cfg,
    base_sim_cfg,
    base_pattern_cfg,
    base_shape_cfg,
    bounds_dict,
    injection_fn,
    objective_fns,
):
    init_metric, update_metric, finalize_metric = objective_fns

    # Precompute safe starting arrays outside the JIT loop
    Time_ini, Beta_ini, Load_ini, D_ini, V_ini = get_initialization_arrays(
        base_sim_cfg, base_phys_cfg, base_shape_cfg, scenario="impact"
    )

    def loss_fn(raw_vars):
        # 1. Map to bounded physical variables
        bounded_params = get_bounded_params(raw_vars, bounds_dict)

        # 2. Inject parameters into configs
        phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg = injection_fn(
            bounded_params,
            base_phys_cfg,
            base_grid_cfg,
            base_sim_cfg,
            base_pattern_cfg,
            base_shape_cfg,
        )

        # 3. Initialize state
        state = create_initial_state(
            grid_cfg,
            static_shape,
            D_init=D_ini[-1],
            V_init=V_ini[-1],
            t_init=Time_ini[-1],
        )

        # 4. Build modular chunk step
        chunk_step_fn = make_chunk_step(
            X, Y, static_shape, pattern_cfg, K_fft, phys_cfg, grid_cfg, sim_cfg
        )

        num_chunks = sim_cfg.NT_total // sim_cfg.chunk_size

        # 5. Generic scan loop with modular objective tracking
        def loop_body(carry, _):
            curr_state, curr_metric = carry
            next_state, history = chunk_step_fn(curr_state)

            next_metric = update_metric(curr_metric, history)
            return (next_state, next_metric), None

        init_carry = (state, init_metric())
        final_carry, _ = jax.lax.scan(loop_body, init_carry, None, length=num_chunks)

        _, final_metric = final_carry
        return finalize_metric(final_metric)

    return loss_fn
