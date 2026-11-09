from dataclasses import replace

import jax.numpy as jnp

from config import (
    GridConfig,
    IntegrationScheme,
    PatternConfig,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)
from src.physics.elasticity import compute_deformation, precompute_elastic_kernels
from src.physics.shapes import (
    apply_fractal_roughness,
    compute_dynamic_shape,
    generate_base_shape,
)
from src.solvers.linear import (
    build_dense_elastic_matrix,
    get_multigrid_levels,
    resolve_elastic_weight,
    solve_pressure,
)
from src.state import SimulationState, create_initial_state
from src.utils.grid import grid_coords


def setup_domain(grid_cfg: GridConfig, shape_cfg: ShapeConfig, rng_key):
    """
    Builds the static domain arrays shared by the simulation and
    optimization entrypoints.
    """
    x, X, Y = grid_coords(grid_cfg)
    base_shape = generate_base_shape(X, Y, shape_cfg)
    static_shape = apply_fractal_roughness(base_shape, X, Y, shape_cfg, rng_key)
    k_fft = precompute_elastic_kernels(grid_cfg.N, grid_cfg.dx)
    return x, X, Y, base_shape, static_shape, k_fft


def get_initialization_arrays(
    sim_cfg: SimulationConfig,
    phys_cfg: PhysicsConfig,
    shape_cfg: ShapeConfig,
):
    """
    Generates time-series arrays for the initialization phase based on the
    targeted startup scenario.
    """
    scenario = sim_cfg.scenario
    safety_buffer = 1.5 * shape_cfg.roughness_amp if shape_cfg.add_roughness else 0.0
    t1 = -sim_cfg.NT_ini * sim_cfg.dt
    time_ini = jnp.linspace(t1, 0.0, sim_cfg.NT_ini + 1, dtype=jnp.float64)

    if scenario == "impact":
        beta_ini = phys_cfg.beta_sliding * (1.0 - time_ini / t1)

        load_ini = jnp.zeros_like(time_ini)
        d_ini = (sim_cfg.initial_gap + safety_buffer) - (
            time_ini - (time_ini**2) / (2.0 * t1)
        )
        v_ini = -1.0 + time_ini / t1

    elif scenario in ("tribology", "leidenfrost"):
        d_start = sim_cfg.initial_gap + safety_buffer
        d_ini = jnp.full_like(time_ini, d_start)
        v_ini = jnp.zeros_like(time_ini)

        nt_load = sim_cfg.NT_ini // 2
        nt_slide = sim_cfg.NT_ini - nt_load

        load_ramp = jnp.linspace(0.0, phys_cfg.target_load, nt_load, endpoint=False)
        beta_zero = jnp.zeros(nt_load)
        load_steady = jnp.full(nt_slide + 1, phys_cfg.target_load)

        target_beta = phys_cfg.beta_sliding
        beta_ramp = jnp.linspace(0.0, target_beta, nt_slide + 1)

        load_ini = jnp.concatenate([load_ramp, load_steady])
        beta_ini = jnp.concatenate([beta_zero, beta_ramp])

    elif scenario == "adhesion":
        beta_ini = jnp.zeros_like(time_ini)
        load_ini = jnp.zeros_like(time_ini)

        # Steady-gap start so fluid and elastic fields equilibrate before pulling
        d_start = sim_cfg.initial_gap + safety_buffer
        d_ini = jnp.full_like(time_ini, d_start)
        v_ini = jnp.zeros_like(time_ini)

    elif scenario == "steady_sliding":
        # Wu's steady-state indentation parameter (h0/h_infty = -0.1)
        d_start = sim_cfg.initial_gap + safety_buffer
        d_target = -1.0  # Target indentation

        # Ramp vertical position downward so pressure builds elastic deflection
        d_ini = jnp.linspace(d_start, d_target, sim_cfg.NT_ini + 1)
        v_ini = jnp.full_like(
            time_ini, (d_target - d_start) / (sim_cfg.NT_ini * sim_cfg.dt)
        )
        load_ini = jnp.zeros_like(time_ini)

        # Ramp sliding velocity
        target_beta = phys_cfg.beta_sliding
        beta_ini = jnp.linspace(0.0, target_beta, sim_cfg.NT_ini + 1)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    x_shift_ini = jnp.concatenate(
        [jnp.array([0.0]), jnp.cumsum(beta_ini[:-1] * sim_cfg.dt * 2.0)]
    )

    return time_ini, beta_ini, load_ini, d_ini, v_ini, x_shift_ini


def run_initialization_phase(
    X,
    Y,
    static_shape,
    k_fft,
    grid_cfg: GridConfig,
    phys_cfg: PhysicsConfig,
    shape_cfg: ShapeConfig,
    pattern_cfg: PatternConfig,
    sim_cfg: SimulationConfig,
    dense_elastic_matrix=None,
) -> SimulationState:
    """
    Runs the startup steps that ramp impact / sliding conditions before the
    jitted chunk loop is entered.
    """
    time_ini, beta_ini, load_ini, d_ini, v_ini, x_shift_ini = get_initialization_arrays(
        sim_cfg, phys_cfg, shape_cfg
    )
    state = create_initial_state(
        grid_cfg, static_shape, d_init=d_ini[0], v_init=v_ini[0], t_init=time_ini[0]
    )

    print(f"Executing {sim_cfg.scenario} initialization phase...")
    is_load_control = phys_cfg.scheme == IntegrationScheme.LOAD_CONTROL

    # Smoother K_00 weight, same resolution as the chunk loop (None = adaptive)
    k00_weight = resolve_elastic_weight(sim_cfg.elastic_weight_factor, grid_cfg.N)

    # Haar detail-split smoother/operator, same resolution as the chunk loop
    haar_split = sim_cfg.haar_split

    # Per-solve regime dispatch, same resolution as the chunk loop
    haar_auto = sim_cfg.haar_auto
    haar_margin = sim_cfg.haar_margin

    if dense_elastic_matrix is None:
        multigrid_levels = get_multigrid_levels(grid_cfg)
        n_coarsest = grid_cfg.N // (2 ** (multigrid_levels - 1))
        k_fft_coarsest = precompute_elastic_kernels(
            n_coarsest, grid_cfg.dx * (2 ** (multigrid_levels - 1))
        )
        dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, n_coarsest)

    for i in range(sim_cfg.NT_ini):
        # Advance-then-stamp (same convention as the chunk loop): h at step
        # i+1 carries the topography at x_shift_ini[i+1], and the solve pays
        # for the exact shape increment within the step.
        shape_start = compute_dynamic_shape(
            X, Y, static_shape, x_shift_ini[i], pattern_cfg
        )
        shape_end = compute_dynamic_shape(
            X, Y, static_shape, x_shift_ini[i + 1], pattern_cfg
        )
        delta_s = shape_end - shape_start

        current_load = (
            float(load_ini[i + 1]) if is_load_control else phys_cfg.target_load
        )
        current_cfg = replace(phys_cfg, beta_sliding=float(beta_ini[i + 1]))

        # Non-load-control schemes prescribe kinematics from the ramp arrays,
        # so force the fixed-velocity solve path: INERTIAL would otherwise run
        # the implicit two-solve split and return a pressure inconsistent with
        # the prescribed d_ini/v_ini ramp.
        solver_cfg = (
            current_cfg
            if is_load_control
            else replace(current_cfg, scheme=IntegrationScheme.PRESCRIBED_KINEMATICS)
        )

        p_new, v_sol, _, p_sq_new, _, _ = solve_pressure(
            p_guess=state.p,
            w_old=state.w,
            h_old=state.h,
            h_eval=state.h,  # Explicit conductivity
            v_guess=state.V,
            k_fft=k_fft,
            dt=sim_cfg.dt,
            dx=grid_cfg.dx,
            stokes=phys_cfg.stokes,
            target_load=current_load,
            cfg=solver_cfg,
            grid_cfg=grid_cfg,
            tol=sim_cfg.tolerance,
            maxiter=sim_cfg.max_iter,
            use_cavitation=sim_cfg.use_cavitation,
            dense_elastic_matrix=dense_elastic_matrix,
            count_iterations=sim_cfg.count_iterations,
            batch_solves=sim_cfg.batch_solves,
            delta_s=delta_s,
            k00_weight=k00_weight,
            haar_split=haar_split,
            haar_auto=haar_auto,
            haar_margin=haar_margin,
        )

        w_new = compute_deformation(p_new, k_fft)

        current_v = v_sol if is_load_control else v_ini[i + 1]
        current_d = (
            (state.D + current_v * sim_cfg.dt) if is_load_control else d_ini[i + 1]
        )

        h_new = current_d + shape_end + w_new

        state = state.replace(
            p=p_new,
            p_sq=p_sq_new,
            w=w_new,
            h=h_new,
            D=current_d,
            V=current_v,
            t=state.t + sim_cfg.dt,
            step=state.step + 1,
            x_shift=x_shift_ini[i + 1],
        )

    return state
