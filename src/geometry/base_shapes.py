"""Base rigid-body shape evaluators on the (N, N) mesh.

Each evaluator is a pure function of the grid coordinates and the shared
``ShapeConfig``. They are dispatched through ``BASE_SHAPE_REGISTRY`` by
``generate_base_shape``; to add a shape, add an enum member in ``config.py``
and an entry here (see ``src/geometry/__init__.py`` for the full checklist).
"""

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp

from config import ShapeConfig, ShapeType


def _axisymmetric(X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig) -> jnp.ndarray:
    R = jnp.sqrt(X**2 + Y**2)
    return 0.5 * (R**cfg.n)


def _ellipsoid(X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig) -> jnp.ndarray:
    R = jnp.sqrt((X / cfg.aspect_ratio) ** 2 + Y**2)
    return 0.5 * (R**cfg.n)


def _lobe(X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig) -> jnp.ndarray:
    theta = jnp.arctan2(Y, X)
    R = jnp.sqrt((X / cfg.aspect_ratio) ** 2 + Y**2)
    r_mod = R * (1.0 + cfg.A_lobs * jnp.cos(cfg.n_lobs * theta))
    return 0.5 * (r_mod**cfg.n)


def _flat(X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig) -> jnp.ndarray:
    return jnp.zeros_like(X)


BASE_SHAPE_REGISTRY: dict[
    ShapeType, Callable[[jnp.ndarray, jnp.ndarray, ShapeConfig], jnp.ndarray]
] = {
    ShapeType.AXISYMMETRIC: _axisymmetric,
    ShapeType.ELLIPSOID: _ellipsoid,
    ShapeType.LOBE: _lobe,
    ShapeType.FLAT: _flat,
}


@functools.partial(jax.jit, static_argnums=(2,))
def generate_base_shape(
    X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig
) -> jnp.ndarray:
    return BASE_SHAPE_REGISTRY[cfg.shape_type](X, Y, cfg)
