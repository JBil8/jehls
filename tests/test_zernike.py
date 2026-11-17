import os

# Force JAX to use 64-bit precision at the environment level before it loads
os.environ["JAX_ENABLE_X64"] = "True"

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from numpy import testing as npt

from config import (
    GridConfig,
    IntegrationScheme,
    PatternConfig,
    PatternType,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)
from optimization.bounds import get_bounded_params
from optimization.designs import get_zernike_slider_design
from optimization.loss import create_loss_function
from optimization.objectives import get_tribology_friction_objective
from src.physics.initialization import setup_domain
from src.physics.shapes import compute_dynamic_shape
from src.utils.cli import build_config, generate_context_aware_hash, get_parser
from src.utils.grid import grid_coords

# Ensure config is locked to 64-bit
jax.config.update("jax_enable_x64", True)

RAD = 1.25
MAX_AMP = 0.10


def _zernike_cfg(coeffs, max_amp=MAX_AMP, radius=RAD):
    return PatternConfig(
        pattern_enable=True,
        pattern_type=PatternType.ZERNIKE_SLIDER,
        zernike_radius=radius,
        zernike_max_amp=max_amp,
        zernike_coeffs=tuple(coeffs),
    )


def _grid(n, L=3.0):
    _x, X, Y = grid_coords(GridConfig(N=n, L=L))
    return X, Y


def test_zernike_pattern_bounded():
    """The tanh envelope caps the pointwise excursion even when all 12 modes
    constructively interfere: |pattern| <= zernike_max_amp."""
    X, Y = _grid(128)
    base = jnp.zeros_like(X)
    for coeffs in (
        (0.08,) * 12,
        (-0.08,) * 12,
        tuple(0.08 * (-1.0) ** i for i in range(12)),
    ):
        shape = compute_dynamic_shape(X, Y, base, 0.0, _zernike_cfg(coeffs))
        assert float(jnp.max(jnp.abs(shape))) <= MAX_AMP + 1e-12
        assert bool(jnp.all(jnp.isfinite(shape)))


def test_zernike_stationary_shift_invariance():
    """ZERNIKE_SLIDER is attached to the stationary slider: the shape must be
    exactly independent of x_shift, which makes the engine's delta_s vanish
    bitwise and keeps the sliding mass balance trivially closed."""
    X, Y = _grid(64)
    base = jnp.zeros_like(X)
    cfg = _zernike_cfg(
        (0.05, -0.02, 0.03, 0.04, -0.01, 0.02, 0.0, -0.03, 0.01, 0.02, -0.04, 0.01)
    )
    s0 = compute_dynamic_shape(X, Y, base, 0.0, cfg)
    s1 = compute_dynamic_shape(X, Y, base, 0.7, cfg)
    npt.assert_array_equal(np.asarray(s0), np.asarray(s1))


def test_zernike_compact_support():
    """The C2 window annihilates the pattern at and beyond zernike_radius, so
    the topography never reaches the Dirichlet pressure boundary."""
    X, Y = _grid(64)
    base = jnp.zeros_like(X)
    shape = compute_dynamic_shape(X, Y, base, 0.0, _zernike_cfg((0.08,) * 12))
    outside = np.asarray(X**2 + Y**2) >= RAD**2
    assert bool(np.any(outside))  # domain extends past the window edge
    npt.assert_array_equal(np.asarray(shape)[outside], 0.0)


def test_zernike_modes_match_trig_reference():
    """The polynomial-form modes must reproduce the textbook
    R_n^m(rho) * cos(m*theta) evaluation up to float64 round-off."""
    X, Y = _grid(64)
    base = jnp.zeros_like(X)
    coeffs = (
        0.03,
        -0.02,
        0.01,
        0.05,
        -0.04,
        0.02,
        0.01,
        -0.03,
        0.02,
        0.01,
        -0.02,
        0.04,
    )
    shape = compute_dynamic_shape(X, Y, base, 0.0, _zernike_cfg(coeffs))

    rho = jnp.sqrt(X**2 + Y**2) / RAD
    theta = jnp.arctan2(Y, X)
    ref_modes = jnp.stack(
        [
            rho * jnp.cos(theta),
            2.0 * rho**2 - 1.0,
            rho**2 * jnp.cos(2.0 * theta),
            (3.0 * rho**3 - 2.0 * rho) * jnp.cos(theta),
            rho**3 * jnp.cos(3.0 * theta),
            6.0 * rho**4 - 6.0 * rho**2 + 1.0,
            (4.0 * rho**4 - 3.0 * rho**2) * jnp.cos(2.0 * theta),
            rho**4 * jnp.cos(4.0 * theta),
            (10.0 * rho**5 - 12.0 * rho**3 + 3.0 * rho) * jnp.cos(theta),
            (5.0 * rho**5 - 4.0 * rho**3) * jnp.cos(3.0 * theta),
            20.0 * rho**6 - 30.0 * rho**4 + 12.0 * rho**2 - 1.0,
            (15.0 * rho**6 - 20.0 * rho**4 + 6.0 * rho**2) * jnp.cos(2.0 * theta),
        ],
        axis=0,
    )
    raw = jnp.tensordot(jnp.asarray(coeffs), ref_modes, axes=(0, 0))
    window = jnp.where(rho < 1.0, (1.0 - rho**2) ** 3, 0.0)
    reference = MAX_AMP * jnp.tanh((window * raw) / (MAX_AMP + 1e-12))

    npt.assert_allclose(
        np.asarray(shape), np.asarray(reference), rtol=1e-10, atol=1e-12
    )


def test_zernike_ad_through_production_path():
    """The production compute_dynamic_shape keeps static_argnums=(4,). Under an
    outer jit with a traced PatternConfig (the optimization path) JAX inlines
    the inner boundary, so the coefficients flow as dynamic pytree children
    with a single compile and an exact adjoint. Regression guard against
    future refactors that would bake cfg statically into the program."""
    X, Y = _grid(64)
    base = jnp.zeros_like(X)

    def loss_fn(a):
        cfg = _zernike_cfg((a, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        return jnp.sum(compute_dynamic_shape(X, Y, base, 0.0, cfg))

    grad = float(jax.jit(jax.grad(loss_fn))(jnp.array(0.05)))
    eps = 1e-6
    fd = (
        float(jax.jit(loss_fn)(jnp.array(0.05 + eps)))
        - float(jax.jit(loss_fn)(jnp.array(0.05 - eps)))
    ) / (2.0 * eps)
    npt.assert_allclose(grad, fd, rtol=1e-6, atol=1e-8)


def test_zernike_gradient_finite_at_exact_origin_node():
    """A hand-built grid containing (0, 0) exactly (odd-N cell-centered grids
    put a node there): the polynomial form keeps forward values and adjoint
    gradients finite where a trig/arctan2 evaluation would return NaN."""
    x1d = jnp.linspace(-1.0, 1.0, 5)
    X, Y = jnp.meshgrid(x1d, x1d, indexing="ij")
    base = jnp.zeros_like(X)
    assert float(jnp.min(X**2 + Y**2)) == 0.0  # origin is a grid node

    def loss_fn(a):
        cfg = _zernike_cfg(
            (a, 0.02, -0.03, 0.04, -0.02, 0.05, 0.01, -0.04, 0.03, -0.01, 0.02, -0.05)
        )
        return jnp.sum(compute_dynamic_shape(X, Y, base, 0.0, cfg))

    assert jnp.isfinite(loss_fn(jnp.array(0.05)))
    assert jnp.isfinite(jax.grad(loss_fn)(jnp.array(0.05)))


def test_zernike_cli_parsing_and_hash():
    """--zernike_coeffs parses comma-separated floats into a 12-tuple, and the
    run-dir hash separates different coefficient sets (PATTERN_DEPS entry)."""
    parser = get_parser()
    argv = [
        "--scenario",
        "tribology",
        "--pattern_enable",
        "True",
        "--pattern_type",
        "zernike_slider",
    ]
    args = parser.parse_args(
        argv + ["--zernike_coeffs", "0.01,-0.02,0.03,0,0,0.04,0,0,0,0,0,-0.01"]
    )
    assert args.zernike_coeffs == (
        0.01,
        -0.02,
        0.03,
        0.0,
        0.0,
        0.04,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.01,
    )

    p_cfg = build_config(args, PatternConfig)
    assert isinstance(p_cfg.zernike_coeffs, tuple)
    assert len(p_cfg.zernike_coeffs) == 12

    args_default = parser.parse_args(argv)
    assert args_default.zernike_coeffs == (0.0,) * 12
    assert generate_context_aware_hash(args) != generate_context_aware_hash(
        args_default
    )


def test_zernike_design_starts_at_zero():
    """Symmetric bounds map raw = 0 (sigmoid(0) = 0.5) to coefficients of
    exactly 0.0: step 0 of the optimizer is an unperturbed smooth sphere."""
    bounds, _injection_fn = get_zernike_slider_design()
    bounded = get_bounded_params({k: jnp.array(0.0) for k in bounds}, bounds)
    assert len(bounded) == 12
    for value in bounded.values():
        npt.assert_allclose(float(value), 0.0, atol=1e-15)


@pytest.mark.slow
def test_zernike_design_end_to_end_gradient():
    """Full adjoint through the unrolled simulation with the zernike design.
    The FD reference is evaluated around a non-zero baseline (raw = 0.5, so
    the pattern is present): at raw = 0 the coefficients are exactly zero and
    the eps-perturbed friction signal would drown in CG solver noise."""
    bounds, injection_fn = get_zernike_slider_design()
    shape_cfg = ShapeConfig()
    grid_cfg = GridConfig(N=64, L=3.0)
    phys_cfg = PhysicsConfig(
        scheme=IntegrationScheme.LOAD_CONTROL,
        stokes=100.0,
        target_load=0.2,
        beta_sliding=1.0,
    )
    sim_cfg = SimulationConfig(
        dt=1e-2,
        NT_ini=2,
        NT_total=2,
        chunk_size=1,
        scenario="tribology",
        tolerance=1e-9,
        max_iter=200,
    )

    _x, X, Y, _base_shape, static_shape, k_fft = setup_domain(
        grid_cfg, shape_cfg, jax.random.PRNGKey(0)
    )

    loss_fn = create_loss_function(
        X,
        Y,
        static_shape,
        k_fft,
        base_phys_cfg=phys_cfg,
        base_grid_cfg=grid_cfg,
        base_sim_cfg=sim_cfg,
        base_pattern_cfg=PatternConfig(),
        base_shape_cfg=shape_cfg,
        bounds_dict=bounds,
        injection_fn=injection_fn,
        objective_fns=get_tribology_friction_objective(warmup_chunks=1),
    )

    raw_vars = {k: jnp.array(0.5) for k in bounds}

    # Guard against a vacuous pass: if every gradient were zero, the FD
    # comparison below would agree trivially
    (loss, _history), grads = jax.value_and_grad(loss_fn, has_aux=True)(raw_vars)
    assert jnp.isfinite(loss)
    for grad in grads.values():
        assert jnp.isfinite(grad)
    assert float(grads["z_00"]) != 0.0

    # FD reference on two representative modes (X-asymmetric tilt lever and a
    # radial defocus) with the remaining ten held fixed
    def scalar_loss(two):
        return loss_fn({**raw_vars, **two})[0]

    # Same tolerance rationale as the chevron test: eps=1e-4 balances FD
    # truncation against residual solver noise (tol=1e-9 here)
    check_grads(
        scalar_loss,
        ({"z_00": raw_vars["z_00"], "z_01": raw_vars["z_01"]},),
        order=1,
        modes=("rev",),
        eps=1e-4,
        rtol=1e-3,
        atol=1e-5,
    )
