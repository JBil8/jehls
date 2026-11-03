import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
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
from optimization.api import (
    DEFAULT_LR,
    DEFAULT_NUM_STEPS,
    _resolve_design,
    _resolve_objective,
    _resolve_optimizer_settings,
    add_optimization_args,
    run_inverse_design,
)
from optimization.bounds import get_bounded_params
from optimization.loss import create_loss_function
from optimization.objectives import (
    get_impact_restitution_objective,
    get_tribology_friction_objective,
)
from src.physics.initialization import setup_domain
from src.state import ChunkHistory
from src.utils.cli import get_parser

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


def test_inverse_design_gradient_flows_inertial():
    # INERTIAL runs the implicit two-solve split (p0, pV) plus the closed-form
    # V^{n+1} inside the unrolled loss, the path of impact inverse design.
    # scenario="impact" starts the unrolled sim at the ramp endpoint v=-1 so
    # squeeze pressure (and hence Fx) is nonzero from the first step; the
    # friction objective is the vehicle because impact_restitution would clamp
    # at zero (no rebound within a few steps) and give vacuous gradients
    shape_cfg = ShapeConfig()
    grid_cfg = GridConfig(N=32, L=3.0)
    phys_cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=100.0,
        target_load=0.0,
        beta_sliding=1.0,
    )
    sim_cfg = SimulationConfig(
        dt=1e-2,
        NT_ini=4,
        NT_total=8,
        chunk_size=4,
        scenario="impact",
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

    # Finite loss and gradients through the implicit V^{n+1} closed form
    assert jnp.isfinite(loss)
    for _key, grad in grads.items():
        assert jnp.isfinite(grad)

    assert float(grads["pattern_amp"]) != 0.0


def test_inverse_design_gradient_matches_finite_differences():
    # N=64 is the smallest grid whose differentiated path covers the multigrid
    # recursion (at N=32 get_multigrid_levels returns 1 and v_cycle
    # short-circuits to the coarse cho_solve)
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

    # Guard against a vacuous pass: if every gradient were zero, the FD
    # comparison below would agree trivially
    (loss, _history), grads = jax.value_and_grad(loss_fn, has_aux=True)(raw_vars)
    assert jnp.isfinite(loss)
    for grad in grads.values():
        assert jnp.isfinite(grad)
    assert float(grads["pattern_amp"]) != 0.0

    def scalar_loss(raw_vars):
        # check_grads differentiates the full output; drop the history tuple
        return loss_fn(raw_vars)[0]

    # Reverse mode is what the optimizer (value_and_grad) uses. eps=1e-4
    # balances FD truncation against CG solver noise (tol=1e-6); tolerances
    # are loosened from the 1e-5 float64 default accordingly
    check_grads(
        scalar_loss,
        (raw_vars,),
        order=1,
        modes=("rev",),
        eps=1e-4,
        rtol=1e-3,
        atol=1e-5,
    )


def test_inverse_design_gradient_inertial_matches_finite_differences():
    # Validates the adjoint of the implicit rigid-body update
    # V^{n+1} = (M V^n + dt (int p0 - F_ext)) / (M - dt int pV) against finite
    # differences: the closed form couples the two CG solutions, so a wrong
    # transpose through load0/loadV or the denominator would show up here
    shape_cfg = ShapeConfig()
    grid_cfg = GridConfig(N=64, L=3.0)
    phys_cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL,
        stokes=100.0,
        target_load=0.0,
        beta_sliding=1.0,
    )
    sim_cfg = SimulationConfig(
        dt=1e-2,
        NT_ini=2,
        NT_total=2,
        chunk_size=1,
        scenario="impact",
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

    # Guard against a vacuous pass: if every gradient were zero, the FD
    # comparison below would agree trivially
    (loss, _history), grads = jax.value_and_grad(loss_fn, has_aux=True)(raw_vars)
    assert jnp.isfinite(loss)
    for grad in grads.values():
        assert jnp.isfinite(grad)
    assert float(grads["pattern_amp"]) != 0.0

    def scalar_loss(raw_vars):
        # check_grads differentiates the full output; drop the history tuple
        return loss_fn(raw_vars)[0]

    # Same tolerance rationale as the LOAD_CONTROL variant above: eps=1e-4
    # balances FD truncation against CG solver noise (tol=1e-6)
    check_grads(
        scalar_loss,
        (raw_vars,),
        order=1,
        modes=("rev",),
        eps=1e-4,
        rtol=1e-3,
        atol=1e-5,
    )


@pytest.mark.slow
def test_inverse_design_gradient_finite_differences_slow():
    # Deeper multigrid recursion (3 levels), multi-step chunks and the
    # forward-mode JVP on top of the quick check; opt-in via -m slow
    shape_cfg = ShapeConfig()
    grid_cfg = GridConfig(N=128, L=3.0)
    phys_cfg = PhysicsConfig(
        scheme=IntegrationScheme.LOAD_CONTROL,
        stokes=100.0,
        target_load=0.2,
        beta_sliding=1.0,
    )
    sim_cfg = SimulationConfig(
        dt=1e-2,
        NT_ini=2,
        NT_total=4,
        chunk_size=2,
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
    assert jnp.isfinite(loss)
    for grad in grads.values():
        assert jnp.isfinite(grad)
    assert float(grads["pattern_amp"]) != 0.0

    def scalar_loss(raw_vars):
        return loss_fn(raw_vars)[0]

    check_grads(
        scalar_loss,
        (raw_vars,),
        order=1,
        modes=("fwd", "rev"),
        eps=1e-4,
        rtol=1e-3,
        atol=1e-5,
    )


def _parse_optimization_args(cli_args):
    parser = get_parser()
    add_optimization_args(parser)
    return parser.parse_args(cli_args)


def test_scenario_defaults_reproduce_recorded_experiments():
    # Tribology: chevron design + friction objective with warmup 14 (optimize.py)
    args = _parse_optimization_args(["--scenario", "tribology"])
    bounds, injection_fn, design_name = _resolve_design(args)
    objective_fns, objective_name, objective_params = _resolve_objective(args)
    num_steps, lr = _resolve_optimizer_settings(args)

    assert design_name == "chevron_texture"
    assert bounds == {
        "pattern_amp": (0.0, 0.1),
        "wavelength": (0.1, 1.0),
        "angle": (0.0, jnp.pi / 2),
    }
    assert callable(injection_fn)
    assert objective_name == "tribology_friction"
    assert objective_params == {"warmup_chunks": 14}
    assert len(objective_fns) == 3
    assert num_steps == 60
    assert lr == DEFAULT_LR

    # Impact: ring-defect design + maximized restitution objective (notes)
    args = _parse_optimization_args(["--scenario", "impact"])
    bounds, injection_fn, design_name = _resolve_design(args)
    _objective_fns, objective_name, objective_params = _resolve_objective(args)
    num_steps, lr = _resolve_optimizer_settings(args)

    assert design_name == "ring_defect"
    assert bounds == {
        "pattern_amp": (-0.3, 0.3),
        "pattern_width": (0.1, 0.5),
        "ring_radius": (0.0, 1.5),
    }
    assert callable(injection_fn)
    assert objective_name == "impact_restitution"
    assert objective_params == {"maximize": True}
    assert num_steps == 50


def test_cli_flags_override_scenario_defaults():
    args = _parse_optimization_args(
        [
            "--scenario",
            "impact",
            "--design",
            "chevron_texture",
            "--objective",
            "tribology_friction",
            "--warmup_chunks",
            "3",
            "--num_steps",
            "10",
            "--lr",
            "0.05",
        ]
    )
    bounds, injection_fn, design_name = _resolve_design(args)
    _objective_fns, objective_name, objective_params = _resolve_objective(args)
    num_steps, lr = _resolve_optimizer_settings(args)

    assert design_name == "chevron_texture"
    assert callable(injection_fn)
    assert objective_name == "tribology_friction"
    assert objective_params == {"warmup_chunks": 3}
    assert num_steps == 10
    assert lr == 0.05


def test_objective_flags_dropped_for_foreign_objectives():
    # warmup_chunks only applies to tribology_friction; with the impact
    # objective it is filtered out instead of raising a TypeError
    args = _parse_optimization_args(["--scenario", "impact", "--warmup_chunks", "3"])
    _objective_fns, objective_name, objective_params = _resolve_objective(args)
    assert objective_name == "impact_restitution"
    assert objective_params == {"maximize": True}


def test_explicit_maximize_false_overrides_scenario_default():
    args = _parse_optimization_args(["--scenario", "impact", "--maximize", "false"])
    _objective_fns, _objective_name, objective_params = _resolve_objective(args)
    assert objective_params == {"maximize": False}


def test_unknown_scenario_requires_explicit_design_and_objective():
    args = _parse_optimization_args(["--scenario", "adhesion"])
    with pytest.raises(ValueError, match="--design"):
        _resolve_design(args)
    with pytest.raises(ValueError, match="--objective"):
        _resolve_objective(args)


def test_optimizer_settings_fall_back_to_constants():
    # adhesion has no SCENARIO_DEFAULTS entry: falls back to the module constants
    args = _parse_optimization_args(["--scenario", "adhesion"])
    num_steps, lr = _resolve_optimizer_settings(args)
    assert num_steps == DEFAULT_NUM_STEPS
    assert lr == DEFAULT_LR


def test_bounds_and_injection_fn_must_be_passed_together(monkeypatch):
    # A half-explicit call would pair caller bounds with a CLI-resolved
    # injection_fn (mismatched parameter keys), so it must raise up front
    monkeypatch.setattr(sys, "argv", ["optimize.py", "--scenario", "impact"])

    with pytest.raises(ValueError, match="bounds and injection_fn"):
        run_inverse_design(bounds=BOUNDS)

    with pytest.raises(ValueError, match="bounds and injection_fn"):
        run_inverse_design(injection_fn=_injection_fn)


def test_count_iterations_rejected_for_optimization(monkeypatch):
    # cg_diagnostic has no implicit-diff VJP, so the AD loss must reject the
    # flag up front instead of failing cryptically during differentiation
    monkeypatch.setattr(
        sys,
        "argv",
        ["optimize.py", "--scenario", "impact", "--count_iterations", "True"],
    )
    with pytest.raises(ValueError, match="count_iterations"):
        run_inverse_design()
