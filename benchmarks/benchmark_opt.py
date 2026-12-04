import os
import sys
from dataclasses import replace

# JAX reads the precision flag at import time; set it before ``import jax`` so
# ``src.constants`` builds float64 arrays (see docs/design/gotchas.rst).
os.environ.setdefault("JAX_ENABLE_X64", "True")

# Allow running this file directly from any directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import optax

from config import (
    GridConfig,
    PatternConfig,
    PatternType,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)
from optimization.loss import create_loss_function
from optimization.objectives import get_impact_restitution_objective
from src.physics.initialization import setup_domain
from src.utils.cli import build_config, get_parser

jax.config.update("jax_enable_x64", True)

BOUNDS = {"pattern_amp": (0.0, 0.1)}


def injection_fn(bounded_params, phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg):
    """Trivial single-variable injection: chevron amplitude only, with the
    interpenetration guard mirroring optimize.py."""
    updated_pattern = replace(
        pattern_cfg,
        pattern_enable=True,
        pattern_type=PatternType.CHEVRON,
        pattern_amp=bounded_params["pattern_amp"],
    )

    # Prevent interpenetration: raise the starting gap if the pattern protrudes upwards
    safe_gap = sim_cfg.initial_gap + jnp.maximum(0.0, bounded_params["pattern_amp"])
    updated_sim = replace(sim_cfg, initial_gap=safe_gap)

    return phys_cfg, grid_cfg, updated_sim, updated_pattern, shape_cfg


def main():
    parser = get_parser()
    # parse_known_args lets the profiler pass extra flags without crashing
    parser.add_argument("--num_steps", type=int, default=1, help="Optimization steps")
    args, _ = parser.parse_known_args()

    grid_cfg = build_config(args, GridConfig)
    phys_cfg = build_config(args, PhysicsConfig)
    shape_cfg = build_config(args, ShapeConfig)
    pattern_cfg = build_config(args, PatternConfig)
    sim_cfg = build_config(args, SimulationConfig)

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
        base_pattern_cfg=pattern_cfg,
        base_shape_cfg=shape_cfg,
        bounds_dict=BOUNDS,
        injection_fn=injection_fn,
        objective_fns=get_impact_restitution_objective(initial_impact_velocity=-1.0),
    )

    grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
    opt_vars = {k: jnp.array(0.0) for k in BOUNDS}

    # Compile without executing (the peak VRAM of the whole loss+grad program
    # is set here); step 0 is recomputed in the loop below.
    grad_fn.lower(opt_vars).compile()
    print("Compiled inverse-design program.")

    optimizer = optax.nadam(learning_rate=0.1)
    opt_state = optimizer.init(opt_vars)

    for step in range(args.num_steps):
        (loss, _aux), grads = grad_fn(opt_vars)
        updates, opt_state = optimizer.update(grads, opt_state)
        opt_vars = optax.apply_updates(opt_vars, updates)

        grad_finite = all(bool(jnp.isfinite(g)) for g in grads.values())
        print(f"step={step} loss={float(loss):.6f} grads_finite={grad_finite}")


if __name__ == "__main__":
    main()
