from dataclasses import replace

import jax.numpy as jnp

from config import PatternType
from optimization.api import run_inverse_design
from optimization.objectives import get_impact_restitution_objective

BOUNDS = {
    "pattern_amp": (-0.3, 0.3),
    "pattern_width": (0.05, 0.5),
    "ring_radius": (0.0, 1.5),
}


def injection_fn(bounded_params, phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg):
    updated_pattern = replace(
        pattern_cfg,
        pattern_enable=True,
        pattern_type=PatternType.RING_DEFECT,
        pattern_amp=bounded_params["pattern_amp"],
        pattern_width=bounded_params["pattern_width"],
        ring_radius=bounded_params["ring_radius"],
    )

    # Prevent interpenetration: raise the starting gap if the pattern protrudes upwards
    safe_gap = sim_cfg.initial_gap + jnp.maximum(0.0, bounded_params["pattern_amp"])
    updated_sim = replace(sim_cfg, initial_gap=safe_gap)

    return phys_cfg, grid_cfg, updated_sim, updated_pattern, shape_cfg


if __name__ == "__main__":
    run_inverse_design(
        bounds=BOUNDS,
        injection_fn=injection_fn,
        objective_fns=get_impact_restitution_objective(maximize=True),
        num_steps=50,
        lr=0.1,
    )
