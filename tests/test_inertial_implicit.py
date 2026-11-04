import jax.numpy as jnp
import pytest
from numpy import testing as npt

from config import GridConfig, IntegrationScheme, PhysicsConfig
from src.solvers.linear import solve_pressure

N = 256
L = 2.0
DT = 0.01


def _squeeze_setup():
    """Paraboloid over a fluid film with a small pre-existing deflection."""
    dx = L / N
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    h_old = 0.1 + (X**2 + Y**2) / 2.0
    # Pre-pressurized elastic deflection so the base (V=0) solve is nontrivial
    w_old = 0.01 * jnp.exp(-(X**2 + Y**2) / 0.05)
    # Constant unit kernel: the implicit-velocity identities under test are
    # independent of the (linear) elastic operator, and this keeps it cheap.
    k_fft = jnp.ones((2 * N, N + 1))
    return h_old, w_old, k_fft, dx


def _solve_inertial(h_old, w_old, k_fft, dx, mass, target_load, v_prev):
    cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=100.0,
        mass=mass,
        target_load=target_load,
        beta_sliding=0.0,
    )
    grid_cfg = GridConfig(N=N, L=L)
    p_new, v_new, _, _, _, _ = solve_pressure(
        jnp.zeros_like(h_old),  # p_guess
        w_old,
        h_old,
        h_old,  # h_eval: explicit conductivity
        v_prev,
        k_fft,
        DT,
        dx,
        cfg.stokes,
        cfg.target_load,
        cfg,
        grid_cfg,
    )
    return cfg, p_new, v_new


def test_implicit_velocity_satisfies_newtons_law():
    """V^{n+1} from the two-solve split satisfies the implicit momentum balance."""
    h_old, w_old, k_fft, dx = _squeeze_setup()

    mass, target_load, v_prev = 0.7, 0.05, -0.3
    _, p_new, v_new = _solve_inertial(
        h_old, w_old, k_fft, dx, mass, target_load, v_prev
    )

    force = jnp.sum(p_new) * dx**2
    expected = v_prev + (force - target_load) / mass * DT
    npt.assert_allclose(float(v_new), float(expected), rtol=1e-8, atol=1e-10)


def test_heavier_mass_damps_velocity_update():
    """|V^{n+1} - V^n| decreases strictly with M (denominator M - dt*loadV > M > 0)."""
    h_old, w_old, k_fft, dx = _squeeze_setup()

    target_load, v_prev = 0.05, -0.3
    deltas = []
    for mass in (0.5, 2.0, 20.0):
        _, _, v_new = _solve_inertial(
            h_old, w_old, k_fft, dx, mass, target_load, v_prev
        )
        deltas.append(abs(float(v_new) - v_prev))

    assert deltas[0] > deltas[1] > deltas[2] > 0.0


def test_cavitation_rejected_for_inertial():
    """Half-Sommerfeld clamping is incompatible with the algebraic V-split."""
    h_old, w_old, k_fft, dx = _squeeze_setup()

    cfg = PhysicsConfig(scheme=IntegrationScheme.INERTIAL, stokes=100.0)
    grid_cfg = GridConfig(N=N, L=L)
    with pytest.raises(ValueError, match="Cavitation"):
        solve_pressure(
            jnp.zeros_like(h_old),
            w_old,
            h_old,
            h_old,
            0.0,
            k_fft,
            DT,
            dx,
            cfg.stokes,
            0.0,
            cfg,
            grid_cfg,
            use_cavitation=True,
        )


def test_iteration_diagnostics():
    """--count_iterations swaps in cg_diagnostic: identical solutions + real counts."""
    h_old, w_old, k_fft, dx = _squeeze_setup()

    cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=100.0,
        mass=0.7,
        target_load=0.05,
        beta_sliding=0.0,
    )
    grid_cfg = GridConfig(N=N, L=L)
    args = (
        jnp.zeros_like(h_old),  # p_guess
        w_old,
        h_old,
        h_old,  # h_eval: explicit conductivity
        -0.3,  # v_guess
        k_fft,
        DT,
        dx,
        cfg.stokes,
        cfg.target_load,
        cfg,
        grid_cfg,
    )

    p_ref, v_ref, _, p_sq_ref, n_iter_ref, conv_ref = solve_pressure(*args)
    assert [int(v) for v in n_iter_ref] == [-1, -1]
    assert int(conv_ref) == -1

    p_diag, v_diag, _, p_sq_diag, n_iter, conv = solve_pressure(
        *args, count_iterations=True
    )

    # Same algorithm, same warm-start path: identical solutions
    npt.assert_allclose(p_diag, p_ref, rtol=1e-8, atol=1e-10)
    npt.assert_allclose(float(v_diag), float(v_ref), rtol=1e-8, atol=1e-12)
    npt.assert_allclose(p_sq_diag, p_sq_ref, rtol=1e-8, atol=1e-10)
    assert int(n_iter[0]) >= 1
    assert int(n_iter[1]) >= 1
    assert int(conv) == 1


def test_batched_solves_match_sequential():
    """vmap-over-cg batching must reproduce the sequential two-solve within CG tol."""
    h_old, w_old, k_fft, dx = _squeeze_setup()

    cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=100.0,
        mass=0.7,
        target_load=0.05,
        beta_sliding=0.0,
    )
    grid_cfg = GridConfig(N=N, L=L)

    # Warm-started pV so the production path (stored p_sq) is exercised
    p_sq_prev = -0.01 * jnp.ones_like(h_old)
    args = (
        jnp.zeros_like(h_old),  # p_guess
        w_old,
        h_old,
        h_old,  # h_eval: explicit conductivity
        -0.3,  # v_guess
        k_fft,
        DT,
        dx,
        cfg.stokes,
        cfg.target_load,
        cfg,
        grid_cfg,
    )

    p_seq, v_seq, _, p_sq_seq, _, _ = solve_pressure(*args, pV_guess=p_sq_prev)
    p_bat, v_bat, _, p_sq_bat, _, _ = solve_pressure(
        *args, pV_guess=p_sq_prev, batch_solves=True
    )

    # The early-converged lane jitters in place within tolerance, so the
    # solutions agree to CG precision, not bitwise
    npt.assert_allclose(float(v_bat), float(v_seq), rtol=1e-4, atol=1e-8)
    npt.assert_allclose(p_bat, p_seq, rtol=1e-4, atol=1e-8)
    npt.assert_allclose(p_sq_bat, p_sq_seq, rtol=1e-4, atol=1e-8)


def test_batched_diagnostics_preserve_per_lane_counts():
    """The batched while_loop freezes converged lanes (carry and counter), so
    per-lane iteration counts match the sequential solves exactly even when
    the lanes converge at different iterations."""
    h_old, w_old, k_fft, dx = _squeeze_setup()

    cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=100.0,
        mass=0.7,
        target_load=0.05,
        beta_sliding=0.0,
    )
    grid_cfg = GridConfig(N=N, L=L)
    args = (
        jnp.zeros_like(h_old),  # p_guess
        w_old,
        h_old,
        h_old,  # h_eval: explicit conductivity
        -0.3,  # v_guess
        k_fft,
        DT,
        dx,
        cfg.stokes,
        cfg.target_load,
        cfg,
        grid_cfg,
    )

    # Stage 1: recover the squeeze solution as a high-quality warm start for
    # the pV lane only, so stage 2 produces strongly asymmetric lane counts
    _, _, _, p_sq1, _, _ = solve_pressure(*args, count_iterations=True)

    p_ref, v_ref, _, p_sq_ref, n_seq, _ = solve_pressure(
        *args, pV_guess=p_sq1, count_iterations=True
    )
    p_bat, v_bat, _, p_sq_bat, n_bat, _ = solve_pressure(
        *args, pV_guess=p_sq1, count_iterations=True, batch_solves=True
    )

    # The asymmetry must materialize (pV exits immediately on the exact guess)
    assert int(n_seq[0]) != int(n_seq[1])

    # Solutions equivalent within CG tolerance
    npt.assert_allclose(p_bat, p_ref, rtol=1e-4, atol=1e-8)
    npt.assert_allclose(float(v_bat), float(v_ref), rtol=1e-4, atol=1e-8)
    npt.assert_allclose(p_sq_bat, p_sq_ref, rtol=1e-4, atol=1e-8)

    # Per-lane counts preserved exactly under batching (not the loop maximum)
    assert [int(v) for v in n_bat] == [int(n_seq[0]), int(n_seq[1])]
