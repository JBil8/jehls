from functools import partial

import jax
import jax.numpy as jnp

from config import PhysicsConfig
from src.physics.elasticity import compute_deformation
from src.physics.lubrication import compute_couette_term, reynolds_divergence


@jax.jit
def apply_linear_operator(
    p: jnp.ndarray,
    h_old: jnp.ndarray,
    K_fft: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
    E_star: float,
) -> jnp.ndarray:
    w_p = compute_deformation(p, K_fft, E_star)
    div_p = reynolds_divergence(p, h_old, dx)
    return w_p - dt * stokes * div_p


@partial(jax.jit, static_argnames=["cfg"])
def build_rhs(
    w_old: jnp.ndarray,
    V_new: float,
    dt: float,
    h_old: jnp.ndarray,
    dx: float,
    cfg: PhysicsConfig,
) -> jnp.ndarray:

    # Base normal squeeze kinematics
    rhs = w_old - V_new * dt

    # Optional explicitly-treated source terms
    if cfg.beta_sliding != 0.0:
        couette = compute_couette_term(h_old, dx, cfg.beta_sliding)
        rhs -= dt * couette

    if cfg.thermal_factor != 0.0:
        rhs -= dt * cfg.thermal_factor / h_old

    return rhs
