from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import struct

from config import GridConfig


class ChunkHistory(NamedTuple):
    """Per-step diagnostics; lax.scan stacks each field along axis 0.

    Scalar leaves are `float | jax.Array`: Python floats while building the
    history eagerly, 0-d traced arrays once lax.scan carries them.
    """

    D: float | jax.Array
    V: float | jax.Array
    Fx: float | jax.Array
    Fy: float | jax.Array
    residual: float | jax.Array
    t: float | jax.Array
    Force: float | jax.Array
    hc: float | jax.Array
    hmin: float | jax.Array
    x_shift: float | jax.Array
    n_iter_p0: float | jax.Array = -1.0  # p0 CG iterations (-1: diagnostics off)
    n_iter_pV: float | jax.Array = -1.0  # pV CG iterations (-1: diagnostics off)
    converged: float | jax.Array = -1.0  # both solves converged 0/1 (-1: off)


@struct.dataclass
class SimulationState:
    p: jnp.ndarray
    p_sq: jnp.ndarray  # squeeze-mode pressure pV (CG warm start)
    w: jnp.ndarray
    h: jnp.ndarray
    # Scalar leaves are `float | jax.Array`: Python floats in the eager
    # initialization phase, 0-d traced arrays inside the jitted chunk loop.
    D: float | jax.Array
    V: float | jax.Array
    t: float | jax.Array
    step: int
    Fx: float = 0.0  # tangential force for tribology mode
    Fy: float = 0.0
    residual: float = 0.0  # residual for convergence monitoring
    x_shift: float | jax.Array = 0.0  # cumulative slding distance


def create_initial_state(
    grid_cfg: GridConfig,
    rigid_shape: jnp.ndarray,
    d_init: float | jax.Array,
    v_init: float | jax.Array,
    t_init: float | jax.Array = 0.0,
) -> SimulationState:
    """
    Initializes the PyTree state. All arrays are explicitly sized and typed.
    The gap thickness incorporates the precomputed macroscopic shape and roughness.
    """
    N = grid_cfg.N

    p0 = jnp.zeros((N, N), dtype=jnp.float64)
    p_sq0 = jnp.zeros((N, N), dtype=jnp.float64)
    w0 = jnp.zeros((N, N), dtype=jnp.float64)

    # Gap thickness h is the sum of the rigid geometry, current gap D, and deformation
    h0 = d_init + rigid_shape + w0

    return SimulationState(
        p=p0, p_sq=p_sq0, w=w0, h=h0, D=d_init, V=v_init, t=t_init, step=0
    )
