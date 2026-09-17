import jax.numpy as jnp
from numpy import testing as npt

from config import GridConfig, IntegrationScheme, PhysicsConfig
from src.solvers.linear import solve_pressure


def test_augmented_solver_consistency():
    # Setup Grid and Basic Geometry
    N = 256
    L = 2.0
    dx = L / N
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    # Rigid paraboloid
    R = 1.0
    h_old = 0.1 + (X**2 + Y**2) / (2.0 * R)
    w_old = jnp.zeros_like(h_old)
    k_fft = jnp.ones((2 * N, 2 * N))  # Dummy elastic kernel for test isolation

    # =======================================================
    # Phase 1: Kinematic Forward Solve
    # =======================================================
    cfg_kinematic = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=100.0,
        beta_sliding=0.0,
    )
    grid_cfg = GridConfig(N=N, L=L)

    V_fixed = -1.0  # Approaching at constant velocity
    p_guess = jnp.zeros_like(h_old)

    # Pass 0.0 as target_load since it's ignored in INERTIAL mode
    p_kinematic, V_kinematic, _ = solve_pressure(
        p_guess,
        w_old,
        h_old,
        h_old,
        V_fixed,
        k_fft,
        0.1,
        dx,
        cfg_kinematic.stokes,
        0.0,
        cfg_kinematic,
        grid_cfg,
    )

    # Calculate the exact load this velocity generated
    target_load = float(jnp.sum(p_kinematic) * (dx * dx))

    # =======================================================
    # Phase 2: Load-Controlled Inverse Solve
    # =======================================================
    cfg_load = PhysicsConfig(
        scheme=IntegrationScheme.LOAD_CONTROL,
        stokes=100.0,
        beta_sliding=0.0,
    )

    grid_cfg = GridConfig(N=N, L=L)

    # Intentionally bad guesses to force the solver to work
    bad_v_guess = 0.0
    bad_p_guess = jnp.zeros_like(h_old)

    # Inject the calculated target_load dynamically
    p_load_ctrl, V_load_ctrl, _ = solve_pressure(
        bad_p_guess,
        w_old,
        h_old,
        h_old,
        bad_v_guess,
        k_fft,
        0.1,
        dx,
        cfg_load.stokes,
        target_load,
        cfg_load,
        grid_cfg,
    )

    # =======================================================
    # Assertions
    # =======================================================

    # The load-controlled solver must recover the exact fixed velocity
    npt.assert_allclose(V_load_ctrl, V_fixed, rtol=1e-5, atol=1e-5)

    # The pressure fields must be mathematically identical
    npt.assert_allclose(p_load_ctrl, p_kinematic, rtol=1e-5, atol=1e-5)
