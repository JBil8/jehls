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

    # Start close to contact (h = 0.05)
    R = 1.0
    h_center = 0.005
    h_old = h_center + (X**2 + Y**2) / (2.0 * R)
    w_old = jnp.zeros_like(h_old)

    K_fft = precompute_elastic_kernels(N, dx)

    cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=1.0,
        beta_sliding=0.0,
    )
    grid_cfg = GridConfig(N=N, L=L)

    dt = 0.1
    # Force a massive 0.04 step closure.
    # Without deformation, the new minimum gap would be 0.01.
    V_fixed = -4.0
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
        K_fft,
        dt,
        dx,
        cfg.stokes,
        0.0,
        cfg,
        grid_cfg,
    )
    w_pred = compute_deformation(p_pred, K_fft)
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
        K_fft,
        dt,
        dx,
        cfg.stokes,
        0.0,
        cfg,
        grid_cfg,
    )
    w_corr = compute_deformation(p_corr, K_fft)
    h_corr = h_old + (V_fixed * dt) + w_corr

    # =======================================================
    # Rigorous Physical Assertions
    # =======================================================

    # Mathematical divergence
    # The pressure fields must differ wildly because the conductivity dropped by orders of magnitude.
    max_p_diff = jnp.max(jnp.abs(p_corr - p_pred))
    assert max_p_diff > 0.1, (
        f"Corrector failed to adjust pressure in severe squeeze. Max diff: {max_p_diff}"
    )

    # Elastic Feedback Check
    # Because the corrector generates much higher pressure, it must cause more elastic deformation.
    # Therefore, the corrector's minimum gap must be physically wider than the predictor's.
    assert jnp.min(h_corr) > jnp.min(h_pred), (
        "Corrector failed to prevent gap closure via elastic deformation."
    )
