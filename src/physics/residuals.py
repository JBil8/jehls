import jax
import jax.numpy as jnp

from config import PhysicsConfig
from src.physics.elasticity import compute_deformation
from src.physics.lubrication import compute_couette_term, reynolds_divergence


@jax.jit
def apply_linear_operator(
    p: jnp.ndarray,
    h_old: jnp.ndarray,
    k_fft: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
) -> jnp.ndarray:
    w_p = compute_deformation(p, k_fft)
    div_p = reynolds_divergence(p, h_old, dx)
    return w_p - dt * stokes * div_p


@jax.jit
def build_rhs(
    w_old: jnp.ndarray,
    v_new: float,
    dt: float,
    h_old: jnp.ndarray,
    dx: float,
    cfg: PhysicsConfig,
) -> jnp.ndarray:

    # Base normal squeeze kinematics
    rhs = w_old - v_new * dt

    # Optional explicitly-treated source terms
    couette = compute_couette_term(h_old, dx, cfg.beta_sliding)
    rhs -= dt * couette

    rhs += dt * cfg.stokes * cfg.thermal_factor / h_old

    return rhs
