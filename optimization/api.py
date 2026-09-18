import os

# Force JAX to use 64-bit precision at the environment level before it loads
os.environ["JAX_ENABLE_X64"] = "True"

import jax

from config import (
    GridConfig,
    PatternConfig,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)
from optimization.loss import create_loss_function
from optimization.runner import run_single_seed_optimization
from src.physics.initialization import setup_domain
from src.utils.cli import build_config, get_parser

jax.config.update("jax_enable_x64", True)


def run_inverse_design(bounds, injection_fn, objective_fns, num_steps=30, lr=0.05):
    """
    Core API for inverse design. Parses CLI arguments, sets up the physical domain,
    compiles the loss function, and executes the optimization loop.
    """
    parser = get_parser()
    # parse_known_args lets the user pass custom flags to their script without crashing
    args, _ = parser.parse_known_args()

    grid_cfg = build_config(args, GridConfig)
    phys_cfg = build_config(args, PhysicsConfig)
    shape_cfg = build_config(args, ShapeConfig)
    pattern_cfg = build_config(args, PatternConfig)
    sim_cfg = build_config(args, SimulationConfig)

    x, X, Y, base_shape, static_shape, k_fft = setup_domain(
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
        bounds_dict=bounds,
        injection_fn=injection_fn,
        objective_fns=objective_fns,
    )

    run_single_seed_optimization(loss_fn, bounds, num_steps=num_steps, lr=lr)
