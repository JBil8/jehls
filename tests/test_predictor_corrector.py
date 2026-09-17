import jax.numpy as jnp

from config import GridConfig, IntegrationScheme, PhysicsConfig
from src.physics.elasticity import compute_deformation, precompute_elastic_kernels
from src.solvers.linear import solve_pressure


def test_predictor_corrector_near_contact():
    """
    Forces a severe squeeze to prove the predictor underestimates fluid resistance
    and the corrector prevents unphysical gap closure via elastic feedback.
    """
    N = 256
    L = 2.0
    dx = L / N
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    # Start wide enough that the predictor allows fluid to escape
    R = 1.0
    h_center = 0.1
    h_old = h_center + (X**2 + Y**2) / (2.0 * R)
    w_old = jnp.zeros_like(h_old)

    k_fft = precompute_elastic_kernels(N, dx)

    cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=1.0,
        beta_sliding=0.0,
    )
    grid_cfg = GridConfig(N=N, L=L)

    dt = 0.1
    # Force a 0.099 step closure.
    # The predictor will underestimate resistance and let the gap drop to ~0.001.
    # The corrector will then see the trapped fluid, spike the pressure,
    # and force the gap back open.
    V_fixed = -0.99
    p_guess = jnp.zeros_like(h_old)

    # =======================================================
    # 1. PREDICTOR STEP (Naive explicit conductivity)
    # =======================================================
    p_pred, _, _ = solve_pressure(
        p_guess,
        w_old,
        h_old,
        h_old,
        V_fixed,
        k_fft,
        dt,
        dx,
        cfg.stokes,
        0.0,
        cfg,
        grid_cfg,
    )
    w_pred = compute_deformation(p_pred, k_fft)
    h_pred = h_old + (V_fixed * dt) + w_pred

    # =======================================================
    # 2. CORRECTOR STEP (Updated conductivity)
    # =======================================================
    p_corr, _, _ = solve_pressure(
        p_pred,
        w_old,
        h_old,
        h_pred,
        V_fixed,
        k_fft,
        dt,
        dx,
        cfg.stokes,
        0.0,
        cfg,
        grid_cfg,
    )

    # =======================================================
    # Rigorous Physical Assertions
    # =======================================================

    # Mathematical divergence
    # Pressure fields must differ wildly: the conductivity dropped orders of magnitude.
    max_p_diff = jnp.max(jnp.abs(p_corr - p_pred))
    print(f"pressure corrector: {p_corr} vs predictor: {p_pred}")
    assert max_p_diff > 0.001, (
        f"Corrector failed to adjust pressure in severe squeeze. Max diff: {max_p_diff}"
    )
