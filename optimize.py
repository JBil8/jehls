from dataclasses import replace

import jax.numpy as jnp

from config import PatternType
from optimization.api import run_inverse_design
from optimization.objectives import (
    get_tribology_friction_objective,
)

BOUNDS = {
    "pattern_amp": (0.0, 0.1),
    "wavelength": (1.0, 5.0),
    "angle": (-jnp.pi / 2, jnp.pi / 2),
}


def injection_fn(bounded_params, phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg):
    updated_pattern = replace(
        pattern_cfg,
        pattern_enable=True,
        pattern_type=PatternType.CHEVRON,
        pattern_amp=bounded_params["pattern_amp"],
        wavelength=bounded_params["wavelength"],  # Fixed routing
        angle=bounded_params["angle"],  # Fixed routing
    )

    # Prevent interpenetration: raise the starting gap if the pattern protrudes upwards
    safe_gap = sim_cfg.initial_gap + jnp.maximum(0.0, bounded_params["pattern_amp"])
    updated_sim = replace(sim_cfg, initial_gap=safe_gap)

    return phys_cfg, grid_cfg, updated_sim, updated_pattern, shape_cfg


if __name__ == "__main__":
    run_inverse_design(
        bounds=BOUNDS,
        injection_fn=injection_fn,
        objective_fns=get_tribology_friction_objective(warmup_chunks=2),
        num_steps=50,
        lr=0.1,
    )
