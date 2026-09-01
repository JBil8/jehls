import functools

import jax
import jax.numpy as jnp

from config import PatternConfig, PatternType, ShapeConfig, ShapeType


@functools.partial(jax.jit, static_argnums=(2,))
def generate_base_shape(
    X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig
) -> jnp.ndarray:
    if cfg.shape_type == ShapeType.AXISYMMETRIC:
        R = jnp.sqrt(X**2 + Y**2)
        return cfg.c * (R**cfg.n)
    elif cfg.shape_type == ShapeType.ELLIPSOID:
        R = jnp.sqrt((X / cfg.aspect_ratio) ** 2 + Y**2)
        return cfg.c * (R**cfg.n)
    elif cfg.shape_type == ShapeType.LOBE:
        theta = jnp.arctan2(Y, X)
        R = jnp.sqrt(X**2 + Y**2)
        R_mod = R * (1.0 + cfg.A_lobs * jnp.cos(cfg.n_lobs * theta))
        return cfg.c * (R_mod**cfg.n)
    elif cfg.shape_type == ShapeType.FLAT:
        return jnp.zeros_like(X)
    else:
        raise ValueError(f"Unknown shape type: {cfg.shape_type}")


@functools.partial(jax.jit, static_argnums=(3,))
def apply_roughness(
    base_shape: jnp.ndarray, X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig
) -> jnp.ndarray:
    if not cfg.add_roughness:
        return base_shape

    roughness = (
        cfg.roughness_amp
        * jnp.sin(2.0 * jnp.pi * 5.0 * X)
        * jnp.sin(2.0 * jnp.pi * 5.0 * Y)
    )
    return base_shape + roughness


@functools.partial(jax.jit, static_argnums=(5,))
def compute_dynamic_shape(
    X: jnp.ndarray,
    Y: jnp.ndarray,
    t: float,
    base_shape: jnp.ndarray,
    beta: float,
    cfg: PatternConfig,
) -> jnp.ndarray:
    if not cfg.enable:
        return base_shape

    shifted_X = X - beta * t
    x_local = shifted_X - cfg.start_x

    if cfg.pattern_type == PatternType.GAUSSIAN_DEFECT:
        # A positive amplitude creates a bump; negative creates a dimple
        pattern = cfg.amplitude * jnp.exp(-(x_local**2 + Y**2) / (cfg.width**2))

    elif cfg.pattern_type == PatternType.WAVY_RIDGE:
        k = 2.0 * jnp.pi / cfg.wavelength
        wave = cfg.amplitude * 0.5 * (1.0 - jnp.cos(k * x_local + cfg.phase_shift))
        pattern = jnp.where(x_local > 0, wave, 0.0)

    elif cfg.pattern_type == PatternType.CHEVRON:
        k = 2.0 * jnp.pi / cfg.wavelength
        # Add a small regularization parameter (e.g., eps = 0.01) to round the tip
        eps = 0.01
        y_smoothed = jnp.sqrt(Y**2 + eps**2)

        arg = (
            k * (x_local * jnp.cos(cfg.angle) + y_smoothed * jnp.sin(cfg.angle))
            + cfg.phase_shift
        )
        pattern = cfg.amplitude * 0.5 * (1.0 - jnp.cos(arg))
    else:
        pattern = jnp.zeros_like(X)

    return base_shape + pattern
