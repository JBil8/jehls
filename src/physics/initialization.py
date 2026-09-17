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
from src.solvers.linear import solve_pressure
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
    K_fft = precompute_elastic_kernels(grid_cfg.N, grid_cfg.dx)
    return x, X, Y, base_shape, static_shape, K_fft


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
    Time_ini = jnp.linspace(t1, 0.0, sim_cfg.NT_ini + 1, dtype=jnp.float64)

    if scenario == "impact":
        Beta_ini = phys_cfg.beta_sliding * (1.0 - Time_ini / t1)

        Load_ini = jnp.zeros_like(Time_ini)
        D_ini = (sim_cfg.initial_gap + safety_buffer) - (
            Time_ini - (Time_ini**2) / (2.0 * t1)
        )
        V_ini = -1.0 + Time_ini / t1

    elif scenario in ("tribology", "leidenfrost"):
        D_start = sim_cfg.initial_gap + safety_buffer
        D_ini = jnp.full_like(Time_ini, D_start)
        V_ini = jnp.zeros_like(Time_ini)

        NT_load = sim_cfg.NT_ini // 2
        NT_slide = sim_cfg.NT_ini - NT_load

        load_ramp = jnp.linspace(0.0, phys_cfg.target_load, NT_load, endpoint=False)
        beta_zero = jnp.zeros(NT_load)
        load_steady = jnp.full(NT_slide + 1, phys_cfg.target_load)

        target_beta = phys_cfg.beta_sliding
        beta_ramp = jnp.linspace(0.0, target_beta, NT_slide + 1)

        Load_ini = jnp.concatenate([load_ramp, load_steady])
        Beta_ini = jnp.concatenate([beta_zero, beta_ramp])

    elif scenario == "adhesion":
        Beta_ini = jnp.zeros_like(Time_ini)
        Load_ini = jnp.zeros_like(Time_ini)

        # Steady-gap start so fluid and elastic fields equilibrate before pulling
        D_start = sim_cfg.initial_gap + safety_buffer
        D_ini = jnp.full_like(Time_ini, D_start)
        V_ini = jnp.zeros_like(Time_ini)

    elif scenario == "steady_sliding":
        # Wu's steady-state indentation parameter (h0/h_infty = -0.1)
        D_start = sim_cfg.initial_gap + safety_buffer
        D_target = -1.0  # Target indentation

        # Ramp vertical position downward so pressure builds elastic deflection
        D_ini = jnp.linspace(D_start, D_target, sim_cfg.NT_ini + 1)
        V_ini = jnp.full_like(
            Time_ini, (D_target - D_start) / (sim_cfg.NT_ini * sim_cfg.dt)
        )
        Load_ini = jnp.zeros_like(Time_ini)

        # Ramp sliding velocity
        target_beta = phys_cfg.beta_sliding
        Beta_ini = jnp.linspace(0.0, target_beta, sim_cfg.NT_ini + 1)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    X_shift_init = jnp.concatenate(
        [jnp.array([0.0]), jnp.cumsum(Beta_ini[:-1] * sim_cfg.dt * 2.0)]
    )

    return Time_ini, Beta_ini, Load_ini, D_ini, V_ini, X_shift_init


def run_initialization_phase(
    X,
    Y,
    static_shape,
    K_fft,
    grid_cfg: GridConfig,
    phys_cfg: PhysicsConfig,
    shape_cfg: ShapeConfig,
    pattern_cfg: PatternConfig,
    sim_cfg: SimulationConfig,
) -> SimulationState:
    """
    Runs the startup steps that ramp impact / sliding conditions before the
    jitted chunk loop is entered.
    """
    Time_ini, Beta_ini, Load_ini, D_ini, V_ini, X_shift_ini = get_initialization_arrays(
        sim_cfg, phys_cfg, shape_cfg
    )
    state = create_initial_state(
        grid_cfg, static_shape, D_init=D_ini[0], V_init=V_ini[0], t_init=Time_ini[0]
    )

    print(f"Executing {sim_cfg.scenario} initialization phase...")
    is_load_control = phys_cfg.scheme == IntegrationScheme.LOAD_CONTROL

    for i in range(sim_cfg.NT_ini):
        current_rigid_shape = compute_dynamic_shape(
            X, Y, static_shape, X_shift_ini[i], pattern_cfg
        )

        current_load = (
            float(Load_ini[i + 1]) if is_load_control else phys_cfg.target_load
        )
        current_cfg = replace(phys_cfg, beta_sliding=float(Beta_ini[i + 1]))

        p_new, V_sol, _ = solve_pressure(
            p_guess=state.p,
            w_old=state.w,
            h_old=state.h,
            h_eval=state.h,  # Explicit conductivity
            V_guess=state.V,
            K_fft=K_fft,
            dt=sim_cfg.dt,
            dx=grid_cfg.dx,
            stokes=phys_cfg.stokes,
            target_load=current_load,
            cfg=current_cfg,
            grid_cfg=grid_cfg,
            tol=sim_cfg.tolerance,
            maxiter=sim_cfg.max_iter,
            use_cavitation=sim_cfg.use_cavitation,
        )

        w_new = compute_deformation(p_new, K_fft)

        current_V = V_sol if is_load_control else V_ini[i + 1]
        current_D = (
            (state.D + current_V * sim_cfg.dt) if is_load_control else D_ini[i + 1]
        )

        h_new = current_D + current_rigid_shape + w_new

        state = state.replace(
            p=p_new,
            w=w_new,
            h=h_new,
            D=current_D,
            V=current_V,
            t=state.t + sim_cfg.dt,
            step=state.step + 1,
            x_shift=X_shift_ini[i + 1],
        )

    return state
