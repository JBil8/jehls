"""Sliding/Eulerian surface-pattern evaluators.

Each evaluator is a pure function returning the pattern contribution
(added to the base shape by ``compute_dynamic_shape``). The uniform
signature is ``(X, Y, x_local, cfg)`` where ``x_local = X - x_shift -
start_x`` is supplied by the dispatcher. Non-sliding (Eulerian) patterns
ignore ``x_local`` and use the raw ``X``/``Y`` coordinates.

To add a pattern, add an enum member in ``config.py`` and an entry here
(see ``src/geometry/__init__.py`` for the full checklist).
"""

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp

from config import PatternConfig, PatternType
from src.constants import CHEVRON_TIP_EPS, SPIRAL_CORE_RADIUS


def _none(
    X: jnp.ndarray, Y: jnp.ndarray, x_local: jnp.ndarray, cfg: PatternConfig
) -> jnp.ndarray:
    return jnp.zeros_like(X)


def _gaussian_defect(
    X: jnp.ndarray, Y: jnp.ndarray, x_local: jnp.ndarray, cfg: PatternConfig
) -> jnp.ndarray:
    return cfg.pattern_amp * jnp.exp(-(X**2 + Y**2) / (cfg.pattern_width**2))


def _wavy_ridge(
    X: jnp.ndarray, Y: jnp.ndarray, x_local: jnp.ndarray, cfg: PatternConfig
) -> jnp.ndarray:
    k = 2.0 * jnp.pi / cfg.wavelength
    wave = cfg.pattern_amp * (1.0 - jnp.cos(k * x_local + cfg.phase_shift))
    return jnp.where(x_local > 0, wave, 0.0)


def _chevron(
    X: jnp.ndarray, Y: jnp.ndarray, x_local: jnp.ndarray, cfg: PatternConfig
) -> jnp.ndarray:
    k = 2.0 * jnp.pi / cfg.wavelength
    y_smoothed = jnp.sqrt(Y**2 + CHEVRON_TIP_EPS**2)

    arg = (
        k * (x_local * jnp.cos(cfg.angle) + y_smoothed * jnp.sin(cfg.angle))
        + cfg.phase_shift
    )
    return cfg.pattern_amp * (1.0 - jnp.cos(arg))


def _ring_defect(
    X: jnp.ndarray, Y: jnp.ndarray, x_local: jnp.ndarray, cfg: PatternConfig
) -> jnp.ndarray:
    R = jnp.sqrt(x_local**2 + Y**2)
    return cfg.pattern_amp * jnp.exp(
        -((R - cfg.ring_radius) ** 2) / (cfg.pattern_width**2)
    )


def _spiral(
    X: jnp.ndarray, Y: jnp.ndarray, x_local: jnp.ndarray, cfg: PatternConfig
) -> jnp.ndarray:
    R = jnp.sqrt(x_local**2 + Y**2)
    theta = jnp.arctan2(Y, x_local)
    k = 2.0 * jnp.pi / cfg.wavelength
    arg = k * R - cfg.n_spiral * theta + cfg.phase_shift
    raw_pattern = cfg.pattern_amp * 0.5 * (1.0 - jnp.cos(arg))

    # Force the amplitude to smoothly decay to zero at the origin
    envelope = 1.0 - jnp.exp(-(R**2) / (SPIRAL_CORE_RADIUS**2))

    return raw_pattern * envelope


def _zernike_slider(
    X: jnp.ndarray, Y: jnp.ndarray, x_local: jnp.ndarray, cfg: PatternConfig
) -> jnp.ndarray:
    # Stationary slider topography: evaluated in Eulerian (X, Y) and
    # independent of x_shift, so the engine's delta_s vanishes exactly
    # (same non-sliding class as GAUSSIAN_DEFECT). The Zernike modes
    # Z_n^m = R_n^m(rho) * cos(m*theta) are written as exact polynomials
    # in (X, Y) / zernike_radius — no sqrt / arctan2 — so forward values
    # and adjoint gradients stay finite even at an exact origin node
    # (which odd-N cell-centered grids contain).
    rad = cfg.zernike_radius
    u = X / rad
    v = Y / rad
    rho2 = u**2 + v**2
    rho4 = rho2**2
    rho6 = rho2**3

    # Angular harmonics h_m = Re[(u + i v)^m] = rho^m * cos(m*theta)
    h1 = u
    h2 = u**2 - v**2
    h3 = u**3 - 3.0 * u * v**2
    h4 = u**4 - 6.0 * u**2 * v**2 + v**4

    # 12 zero-mean, Y-symmetric modes up to radial order 6; |R_n^m| <= 1
    # on [0, 1] for every entry
    modes = jnp.stack(
        [
            h1,  # z00 (1,1) X-tilt
            2.0 * rho2 - 1.0,  # z01 (2,0) defocus
            h2,  # z02 (2,2) astigmatism
            (3.0 * rho2 - 2.0) * h1,  # z03 (3,1) primary coma
            h3,  # z04 (3,3) trefoil
            6.0 * rho4 - 6.0 * rho2 + 1.0,  # z05 (4,0) primary spherical
            (4.0 * rho2 - 3.0) * h2,  # z06 (4,2) secondary astigmatism
            h4,  # z07 (4,4) quadrafoil
            (10.0 * rho4 - 12.0 * rho2 + 3.0) * h1,  # z08 (5,1) secondary coma
            (5.0 * rho2 - 4.0) * h3,  # z09 (5,3) secondary trefoil
            20.0 * rho6 - 30.0 * rho4 + 12.0 * rho2 - 1.0,  # z10 (6,0)
            (15.0 * rho4 - 20.0 * rho2 + 6.0) * h2,  # z11 (6,2) tertiary astig.
        ],
        axis=0,
    )

    coeffs = jnp.asarray(cfg.zernike_coeffs)
    raw_sum = jnp.tensordot(coeffs, modes, axes=(0, 0))

    # C2 window: value, slope and curvature vanish at rho = 1
    window = jnp.where(rho2 < 1.0, (1.0 - rho2) ** 3, 0.0)

    # tanh envelope: |pattern| <= zernike_max_amp pointwise, since
    # |window * raw_sum| <= sum(|c_k|). The 1e-12 keeps the division
    # finite for zernike_max_amp = 0 (pattern then exactly zero).
    return cfg.zernike_max_amp * jnp.tanh(
        (window * raw_sum) / (cfg.zernike_max_amp + 1e-12)
    )


PATTERN_REGISTRY: dict[
    PatternType,
    Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray, PatternConfig], jnp.ndarray],
] = {
    PatternType.NONE: _none,
    PatternType.GAUSSIAN_DEFECT: _gaussian_defect,
    PatternType.WAVY_RIDGE: _wavy_ridge,
    PatternType.CHEVRON: _chevron,
    PatternType.RING_DEFECT: _ring_defect,
    PatternType.SPIRAL: _spiral,
    PatternType.ZERNIKE_SLIDER: _zernike_slider,
}


@functools.partial(jax.jit, static_argnums=(4,))
def compute_dynamic_shape(
    X: jnp.ndarray,
    Y: jnp.ndarray,
    base_shape: jnp.ndarray,
    x_shift: float,
    cfg: PatternConfig,
) -> jnp.ndarray:
    if not cfg.pattern_enable:
        return base_shape

    x_local = (X - x_shift) - cfg.start_x
    return base_shape + PATTERN_REGISTRY[cfg.pattern_type](X, Y, x_local, cfg)
