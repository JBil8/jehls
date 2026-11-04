import jax
import jax.numpy as jnp

from config import PhysicsConfig
from src.physics.elasticity import compute_deformation
from src.physics.lubrication import (
    apply_fluid_operator_from_faces,
    compute_couette_term,
    reynolds_divergence,
)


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
def apply_linear_operator_from_faces(
    p: jnp.ndarray,
    k_fft: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
    h3_E: jnp.ndarray,
    h3_W: jnp.ndarray,
    h3_N: jnp.ndarray,
    h3_S: jnp.ndarray,
) -> jnp.ndarray:
    """Same operator as apply_linear_operator, with the harmonic face
    conductivities precomputed once per solve (h_eval is fixed during CG),
    so the per-iteration cost is the FFT elastic matvec + gradients only.
    """
    w_p = compute_deformation(p, k_fft)
    div_p = apply_fluid_operator_from_faces(p, h3_E, h3_W, h3_N, h3_S, dx)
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
