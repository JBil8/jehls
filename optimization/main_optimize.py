from dataclasses import replace

import jax
import jax.numpy as jnp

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
from optimization.runner import run_single_seed_optimization
from src.physics.elasticity import precompute_elastic_kernels
from src.physics.shapes import apply_roughness, generate_base_shape
from src.utils.cli import build_config, get_parser

jax.config.update("jax_enable_x64", True)


def injection_fn(bounded_params, phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg):
    """Injects bounded optimization parameters into the simulation configurations."""
    updated_pattern = replace(
        pattern_cfg,
        pattern_enable=True,
        pattern_type=PatternType.GAUSSIAN_DEFECT,
        pattern_amp=bounded_params["pattern_amp"],
        pattern_width=0.2,
    )
    return phys_cfg, grid_cfg, sim_cfg, updated_pattern, shape_cfg


def main():
    parser = get_parser()
    args = parser.parse_args()

    grid_cfg = build_config(args, GridConfig)
    phys_cfg = build_config(args, PhysicsConfig)
    shape_cfg = build_config(args, ShapeConfig)
    pattern_cfg = build_config(args, PatternConfig)
    sim_cfg = build_config(args, SimulationConfig)

    x = (
        jnp.linspace(-grid_cfg.L / 2, grid_cfg.L / 2, grid_cfg.N, endpoint=False)
        + grid_cfg.dx / 2
    )
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    base_shape = generate_base_shape(X, Y, shape_cfg)
    static_shape = apply_roughness(base_shape, X, Y, shape_cfg)
    K_fft = precompute_elastic_kernels(grid_cfg.N, grid_cfg.dx)

    bounds = {
        "pattern_amp": (-0.15, 0.15),
    }

    objective_fns = get_impact_restitution_objective()

    loss_fn = create_loss_function(
        X,
        Y,
        static_shape,
        K_fft,
        phys_cfg,
        grid_cfg,
        sim_cfg,
        pattern_cfg,
        shape_cfg,
        bounds_dict=bounds,
        injection_fn=injection_fn,
        objective_fns=objective_fns,
    )

    # vmap inherently handles a batch dimension of 1 without requiring code changes to the runner.
    run_single_seed_optimization(loss_fn, bounds, num_steps=30, lr=0.1)


if __name__ == "__main__":
    main()
