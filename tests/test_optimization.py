from dataclasses import replace

import jax
import jax.numpy as jnp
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
from optimization.loss import create_loss_function
from optimization.objectives import (
    get_impact_restitution_objective,
    get_tribology_friction_objective,
)
from src.physics.initialization import setup_domain
from src.state import ChunkHistory

BOUNDS = {
    "pattern_amp": (0.0, 0.1),
    "wavelength": (1.0, 5.0),
    "angle": (0.0, jnp.pi / 2),
}


def _injection_fn(bounded_params, phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg):
    updated_pattern = replace(
        pattern_cfg,
        pattern_enable=True,
        pattern_type=PatternType.CHEVRON,
        pattern_amp=bounded_params["pattern_amp"],
        wavelength=bounded_params["wavelength"],
        angle=bounded_params["angle"],
    )

    # Prevent interpenetration: raise the starting gap if the pattern protrudes upwards
    safe_gap = sim_cfg.initial_gap + jnp.maximum(0.0, bounded_params["pattern_amp"])
    updated_sim = replace(sim_cfg, initial_gap=safe_gap)

    return phys_cfg, grid_cfg, updated_sim, updated_pattern, shape_cfg


def _fake_chunk_history(fx_val, n=2):
    zeros = jnp.zeros(n)
    return ChunkHistory(
        D=zeros,
        V=zeros,
        Fx=jnp.full(n, fx_val),
        Fy=zeros,
        residual=zeros,
        t=zeros,
        Force=zeros,
        hc=jnp.full(n, 0.1),
        hmin=jnp.full(n, 0.1),
        x_shift=zeros,
    )


def test_get_bounded_params_maps_through_sigmoid():
    bounds = {"a": (0.0, 1.0), "b": (2.0, 4.0)}

    # sigmoid(0) = 0.5 maps raw variables to the bound midpoints
    bounded = get_bounded_params({"a": 0.0, "b": 0.0}, bounds)
    npt.assert_allclose(bounded["a"], 0.5, rtol=1e-7, atol=1e-7)
    npt.assert_allclose(bounded["b"], 3.0, rtol=1e-7, atol=1e-7)

    # Sigmoid saturates toward the bound ends without crossing them
    for raw in (-1e9, 1e9):
        val = float(get_bounded_params({"a": raw}, bounds)["a"])
        assert bounds["a"][0] <= val <= bounds["a"][1]


def test_tribology_objective_accumulates_after_warmup():
    init_fn, update_fn, finalize_fn = get_tribology_friction_objective(warmup_chunks=1)

    metric_state = update_fn(init_fn(), _fake_chunk_history(0.5))  # warmup: skipped
    metric_state = update_fn(metric_state, _fake_chunk_history(0.5))  # counted
    npt.assert_allclose(finalize_fn(metric_state), 0.5, rtol=1e-7, atol=1e-7)


def test_tribology_objective_zero_when_warmup_ge_chunks():
    # Documents the current edge: when every chunk falls inside the warmup
    # window, finalize_fn clamps valid_chunks to 1 with a zero accumulator,
    # i.e. the objective silently yields 0 (no learning signal).
    init_fn, update_fn, finalize_fn = get_tribology_friction_objective(warmup_chunks=5)

    metric_state = update_fn(init_fn(), _fake_chunk_history(0.5))
    assert float(finalize_fn(metric_state)) == 0.0


def test_impact_restitution_clamps_compressed_state():
    init_fn, _update_fn, finalize_fn = get_impact_restitution_objective(
        initial_impact_velocity=-1.0
    )

    # V < 0 (still approaching): no rebound credit
    assert float(finalize_fn(jnp.array(-0.2))) == 0.0

    # Rebounding state: positive restitution coefficient
    npt.assert_allclose(finalize_fn(jnp.array(0.5)), 0.5, rtol=1e-7, atol=1e-7)


def test_inverse_design_gradient_flows():
    shape_cfg = ShapeConfig()
    grid_cfg = GridConfig(N=32, L=3.0)
    phys_cfg = PhysicsConfig(
        scheme=IntegrationScheme.LOAD_CONTROL,
        stokes=100.0,
        target_load=0.2,
        beta_sliding=1.0,
    )
    sim_cfg = SimulationConfig(
        dt=1e-2,
        NT_ini=4,
        NT_total=8,
        chunk_size=4,
        scenario="tribology",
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
        bounds_dict=BOUNDS,
        injection_fn=_injection_fn,
        objective_fns=get_tribology_friction_objective(warmup_chunks=1),
    )

    raw_vars = {k: jnp.array(0.0) for k in BOUNDS}
    (loss, _history), grads = jax.value_and_grad(loss_fn, has_aux=True)(raw_vars)

    # Finite loss and gradients end to end (LOAD_CONTROL CG splits + factored AD)
    assert jnp.isfinite(loss)
    for _key, grad in grads.items():
        assert jnp.isfinite(grad)

    # The chevron pattern must reach the friction objective
    assert float(grads["pattern_amp"]) != 0.0
