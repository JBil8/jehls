import os

# Force JAX to use 64-bit precision at the environment level before it loads
os.environ["JAX_ENABLE_X64"] = "True"

import jax
import jax.numpy as jnp
import numpy as np

from config import (
    GridConfig,
    IntegrationScheme,
    PatternConfig,
    PatternType,
    PhysicsConfig,
    ShapeConfig,
    ShapeType,
    SimulationConfig,
)
from src.physics.elasticity import precompute_elastic_kernels
from src.physics.engine import make_chunk_step
from src.physics.initialization import setup_domain
from src.physics.lubrication import compute_couette_term, reynolds_divergence
from src.physics.shapes import compute_dynamic_shape
from src.solvers.linear import build_dense_elastic_matrix, get_multigrid_levels
from src.state import create_initial_state

# Ensure config is locked to 64-bit
jax.config.update("jax_enable_x64", True)

# dt large enough that the pre-fix lag artifact (|delta_s| ~ 2*beta*dt*|ds/dx|)
# dwarfs the CG tolerance, so the identity test discriminates the bug.
N = 32
L = 2.0
DT = 0.05
BETA = 0.5
STOKES = 100.0


def _make_configs(
    pattern_enable: bool, pattern_type: PatternType = PatternType.RING_DEFECT
):
    grid_cfg = GridConfig(N=N, L=L)
    phys_cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=STOKES,
        mass=1.5708,
        target_load=2.0 * jnp.pi / 3.0,
        beta_sliding=BETA,
    )
    # Ring defect slides with x_shift; GAUSSIAN_DEFECT and ZERNIKE_SLIDER are
    # built from raw X and therefore immobile (Eulerian/stationary class)
    pattern_cfg = PatternConfig(
        pattern_enable=pattern_enable,
        pattern_type=pattern_type,
        pattern_amp=0.1,
        pattern_width=0.1,
        ring_radius=0.4,
        # ZERNIKE_SLIDER arm: window radius < L/2 = 1.0, amplitudes comparable
        # to the ring defect so the identity test stays discriminating
        zernike_radius=0.5,
        zernike_max_amp=0.1,
        zernike_coeffs=(
            (
                0.05,
                0.02,
                -0.03,
                0.04,
                -0.02,
                0.05,
                0.01,
                -0.04,
                0.03,
                -0.01,
                0.02,
                -0.05,
            )
            if pattern_type == PatternType.ZERNIKE_SLIDER
            else (0.0,) * 12
        ),
    )
    sim_cfg = SimulationConfig(
        dt=DT, chunk_size=1, max_iter=200, tolerance=1e-9, NT_ini=1, NT_total=1
    )
    return grid_cfg, phys_cfg, pattern_cfg, sim_cfg


def _run_steps(
    pattern_enable: bool,
    n_steps: int,
    pattern_type: PatternType = PatternType.RING_DEFECT,
):
    """Drive the production chunk loop one step at a time from a state whose
    gap carries the topography at sigma_0 = 0 (the consistent convention)."""
    grid_cfg, phys_cfg, pattern_cfg, sim_cfg = _make_configs(
        pattern_enable, pattern_type
    )
    shape_cfg = ShapeConfig(shape_type=ShapeType.FLAT)  # pattern-only topography
    key = jax.random.PRNGKey(0)
    _x, X, Y, _base, static_shape, k_fft = setup_domain(grid_cfg, shape_cfg, key)

    shape0 = compute_dynamic_shape(X, Y, static_shape, 0.0, pattern_cfg)
    state = create_initial_state(grid_cfg, shape0, d_init=1.0, v_init=0.0)

    multigrid_levels = get_multigrid_levels(grid_cfg)
    n_coarsest = grid_cfg.N // (2 ** (multigrid_levels - 1))
    k_fft_coarsest = precompute_elastic_kernels(
        n_coarsest, grid_cfg.dx * 2 ** (multigrid_levels - 1)
    )
    dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, n_coarsest)

    chunk_step_fn = jax.jit(make_chunk_step(pattern_cfg, phys_cfg, grid_cfg, sim_cfg))

    states = [state]
    for _ in range(n_steps):
        state, _hist = chunk_step_fn(
            state, X, Y, static_shape, k_fft, dense_elastic_matrix
        )
        states.append(state)
    return states, X, Y, static_shape, pattern_cfg, grid_cfg, phys_cfg, sim_cfg


def _assert_step_identity(
    states, X, Y, static_shape, pattern_cfg, grid_cfg, phys_cfg, sim_cfg
):
    """h^{n+1} - h^n must equal both the exact kinematic increment and the
    discrete Reynolds transport (Poiseuille minus explicit Couette)."""
    dt, dx = sim_cfg.dt, grid_cfg.dx
    stokes, beta = phys_cfg.stokes, phys_cfg.beta_sliding

    for n in range(len(states) - 1):
        h0, h1 = states[n].h, states[n + 1].h
        w0, w1 = states[n].w, states[n + 1].w
        p1, v1 = states[n + 1].p, states[n + 1].V

        shape_start = compute_dynamic_shape(
            X, Y, static_shape, states[n].x_shift, pattern_cfg
        )
        shape_end = compute_dynamic_shape(
            X, Y, static_shape, states[n + 1].x_shift, pattern_cfg
        )
        delta_s = shape_end - shape_start

        # 1) Exact kinematic identity (true by construction of h_new)
        np.testing.assert_allclose(
            np.asarray(h1 - h0),
            np.asarray(v1 * dt + delta_s + w1 - w0),
            rtol=0.0,
            atol=1e-12,
        )

        # 2) Discrete Reynolds balance (entrainment form: the explicit
        #    Couette term enters with a minus sign on the transport side):
        #    h^{n+1} - h^n = dt*stokes*div(p; h^n) - dt*beta*dh/dx(h^n).
        #    The invariant the pre-fix scheme violated by exactly delta_s
        #    per step under patterned sliding.
        poiseuille = dt * stokes * reynolds_divergence(p1, h0, dx)
        couette = dt * compute_couette_term(h0, dx, beta)
        residual = float(jnp.max(jnp.abs((h1 - h0) - (poiseuille - couette))))
        scale = max(
            float(jnp.max(jnp.abs(h1 - h0))),
            float(jnp.max(jnp.abs(poiseuille))),
            float(jnp.max(jnp.abs(couette))),
            1e-12,
        )
        assert residual < 1e-5 * scale, (
            f"step {n}: Reynolds balance residual {residual:.3e} "
            f"> 1e-5 * scale {1e-5 * scale:.3e}"
        )


def test_reynolds_identity_patterned_sliding():
    states, X, Y, static_shape, pattern_cfg, grid_cfg, phys_cfg, sim_cfg = _run_steps(
        True, 3
    )
    _assert_step_identity(
        states, X, Y, static_shape, pattern_cfg, grid_cfg, phys_cfg, sim_cfg
    )


def test_gap_stamp_matches_current_shift():
    """The stored gap must carry the topography at the shift recorded for
    that step (pre-fix it lagged by one shift increment)."""
    states, X, Y, static_shape, pattern_cfg, *_ = _run_steps(True, 2)
    s1 = states[1]
    shape_now = compute_dynamic_shape(X, Y, static_shape, s1.x_shift, pattern_cfg)
    np.testing.assert_allclose(
        np.asarray(s1.h),
        np.asarray(s1.D + shape_now + s1.w),
        rtol=1e-12,
        atol=1e-12,
    )


def test_reynolds_identity_unpatterned_sliding():
    """Pattern off: delta_s == 0, sliding transport handled by the explicit
    Couette term alone (the legacy-exact path must keep holding)."""
    states, X, Y, static_shape, pattern_cfg, grid_cfg, phys_cfg, sim_cfg = _run_steps(
        False, 2
    )
    _assert_step_identity(
        states, X, Y, static_shape, pattern_cfg, grid_cfg, phys_cfg, sim_cfg
    )


def test_reynolds_identity_stationary_zernike():
    """ZERNIKE_SLIDER is built from raw X (Eulerian/stationary): shape_end ==
    shape_start bitwise, so delta_s == 0; the entrainment Couette term still
    applies and both identities must close exactly as for unpatterned."""
    states, X, Y, static_shape, pattern_cfg, grid_cfg, phys_cfg, sim_cfg = _run_steps(
        True, 2, pattern_type=PatternType.ZERNIKE_SLIDER
    )

    # Stationary topography: no shape increment between steps, ever
    shape_start = compute_dynamic_shape(
        X, Y, static_shape, states[0].x_shift, pattern_cfg
    )
    shape_end = compute_dynamic_shape(
        X, Y, static_shape, states[1].x_shift, pattern_cfg
    )
    np.testing.assert_array_equal(np.asarray(shape_end - shape_start), 0.0)

    _assert_step_identity(
        states, X, Y, static_shape, pattern_cfg, grid_cfg, phys_cfg, sim_cfg
    )
