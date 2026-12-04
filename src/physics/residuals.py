"""Residual assembly for the semi-implicit Reynolds+Boussinesq system.

:func:`apply_linear_operator` is the matrix-free operator applied by CG, and
:func:`build_rhs` assembles the explicit right-hand side from the previous
deformation, the squeeze term, Couette entrainment, the thermal source and the
exact within-step topography increment.
"""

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
    """Apply the semi-implicit linear operator ``A p``.

    The operator is ``elastic(p) - dt * stokes * div(h^3 grad p)``, with the
    conductivity frozen at the previous step's gap (semi-implicit scheme).

    Args:
        p: Pressure field, shape ``(N, N)``.
        h_old: Previous-step gap used by the fluid operator.
        k_fft: Elastic FFT kernel on the fine grid.
        dt: Time step.
        dx: Grid spacing.
        stokes: Stokes number.

    Returns:
        The operator applied to ``p``, shape ``(N, N)``.
    """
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
    delta_s: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Assemble the explicit right-hand side for one time step.

    The RHS is ``w_old - v_new*dt - dt*Couette + dt*stokes*thermal/h_old``
    plus the exact rigid-topography increment when the geometry moves.

    Args:
        w_old: Previous-step elastic deformation.
        v_new: Velocity used for the explicit squeeze term.
        dt: Time step.
        h_old: Previous-step gap.
        dx: Grid spacing.
        cfg: Physics configuration (sliding speed, Stokes number, thermal
            factor).
        delta_s: Within-step topography increment, or ``None`` when the shape
            does not depend on the sliding shift.

    Returns:
        The right-hand side, shape ``(N, N)``.
    """

    # Base normal squeeze kinematics
    rhs = w_old - v_new * dt

    # Optional explicitly-treated source terms
    couette = compute_couette_term(h_old, dx, cfg.beta_sliding)
    rhs -= dt * couette

    rhs += dt * cfg.stokes * cfg.thermal_factor / h_old

    # Exact rigid-topography transport within the step: a sliding pattern
    # moves from x_shift to x_shift + 2*beta*dt, and the kinematic gap
    # update absorbs that increment, so the mass balance must pay for it
    # here. None = shape does not depend on the shift (legacy bit-identical
    # path for unpatterned / non-sliding configs).
    if delta_s is not None:
        rhs -= delta_s

    return rhs
