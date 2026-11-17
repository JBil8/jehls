"""Design-space definitions for inverse design.

A design-space factory returns ``(bounds, injection_fn)``: the bounded
parameter dict and the injection function mapping the optimized parameters
into the config pytrees. Register new designs in ``DESIGN_REGISTRY`` to make
them selectable from the CLI (``--design``).
"""

from dataclasses import replace

import jax.numpy as jnp

from config import PatternType


def get_chevron_texture_design():
    """Textured-surface design: chevron ridges for friction optimization."""

    bounds = {
        "pattern_amp": (0.0, 0.1),
        "wavelength": (0.1, 1.0),
        "angle": (0.0, jnp.pi / 2),
    }

    def injection_fn(
        bounded_params, phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg
    ):
        updated_pattern = replace(
            pattern_cfg,
            pattern_enable=True,
            pattern_type=PatternType.CHEVRON,
            pattern_amp=bounded_params["pattern_amp"],
            wavelength=bounded_params["wavelength"],
            angle=bounded_params["angle"],
        )

        # Prevent interpenetration: raise the gap if the pattern protrudes
        safe_gap = sim_cfg.initial_gap + jnp.maximum(0.0, bounded_params["pattern_amp"])
        updated_sim = replace(sim_cfg, initial_gap=safe_gap)

        return phys_cfg, grid_cfg, updated_sim, updated_pattern, shape_cfg

    return bounds, injection_fn


def get_ring_defect_design():
    """Impact design: ring defect for restitution optimization."""

    bounds = {
        "pattern_amp": (-0.3, 0.3),
        "pattern_width": (0.1, 0.5),
        "ring_radius": (0.0, 1.5),
    }

    def injection_fn(
        bounded_params, phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg
    ):
        updated_pattern = replace(
            pattern_cfg,
            pattern_enable=True,
            pattern_type=PatternType.RING_DEFECT,
            pattern_amp=bounded_params["pattern_amp"],
            pattern_width=bounded_params["pattern_width"],
            ring_radius=bounded_params["ring_radius"],
        )

        # Prevent interpenetration: raise the gap if the pattern protrudes
        safe_gap = sim_cfg.initial_gap + jnp.maximum(0.0, bounded_params["pattern_amp"])
        updated_sim = replace(sim_cfg, initial_gap=safe_gap)

        return phys_cfg, grid_cfg, updated_sim, updated_pattern, shape_cfg

    return bounds, injection_fn


def get_zernike_slider_design():
    """12-mode Zernike slider topography for steady-state friction reduction."""
    num_modes = 12
    # Symmetric bounds around 0.0 so opt_vars = 0.0 (sigmoid(0) = 0.5 maps to
    # the midpoint) starts at an exactly unperturbed smooth sphere
    bounds = {f"z_{i:02d}": (-0.1, 0.1) for i in range(num_modes)}

    def injection_fn(
        bounded_params, phys_cfg, grid_cfg, sim_cfg, pattern_cfg, shape_cfg
    ):
        coeffs = tuple(bounded_params[f"z_{i:02d}"] for i in range(num_modes))
        max_amp = 0.10

        updated_pattern = replace(
            pattern_cfg,
            pattern_enable=True,
            pattern_type=PatternType.ZERNIKE_SLIDER,
            zernike_radius=1.25,
            zernike_max_amp=max_amp,
            zernike_coeffs=coeffs,
        )

        # Prevent initial interpenetration: |window * raw_sum| <= sum(|c_k|)
        # (every Zernike radial polynomial satisfies |R_n^m| <= 1), so raising
        # the gap by max_amp * tanh(L1 / max_amp) >= max|pattern| bounds the
        # dip smoothly and differentiably in the coefficients
        l1_norm = sum(jnp.abs(c) for c in coeffs)
        safe_gap = sim_cfg.initial_gap + max_amp * jnp.tanh(l1_norm / max_amp)
        updated_sim = replace(sim_cfg, initial_gap=safe_gap)

        return phys_cfg, grid_cfg, updated_sim, updated_pattern, shape_cfg

    return bounds, injection_fn


DESIGN_REGISTRY = {
    "chevron_texture": get_chevron_texture_design,
    "ring_defect": get_ring_defect_design,
    "zernike_slider": get_zernike_slider_design,
}


def get_design(name):
    """Returns ``(bounds, injection_fn)`` for a registered design-space name."""
    return DESIGN_REGISTRY[name]()
