import jax.numpy as jnp

from config import GridConfig, PhysicsConfig, ShapeConfig, SimulationConfig
from src.physics.elasticity import precompute_elastic_kernels
from src.physics.shapes import apply_fractal_roughness, generate_base_shape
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
