import jax
import jax.numpy as jnp
from typing import Tuple

def compute_reynolds_residual(
    p_bar: jnp.ndarray,
    h_bar: jnp.ndarray,
    h_bar_old: jnp.ndarray,
    dt_bar: float,
    phys_cfg,
    grid_cfg
) -> jnp.ndarray:
    """
    Computes the residual of the Reynolds Equation (R = 0).
    
    Equation: 
    beta * Div(h^3 Grad p) - d(h)/dt - Div(U_avg * h) = 0
    
    Ref: Div(U_avg * h) = U_avg * Grad(h) (assuming incompressible/constant U)
    U_avg = (U_wall + U_indenter) / 2
    """
    dx = grid_cfg.dx
    
    # --- 1. Poiseuille Term: Div(h^3 Grad p) ---
    # We use a CONSERVATIVE discretization (staggered grid idea on collocated mesh).
    # Div(F) ~ (F_{i+1/2} - F_{i-1/2}) / dx
    # F_{i+1/2} = h^3_{i+1/2} * (p_{i+1} - p_i) / dx
    
    # Mid-point averaging for h^3
    h3 = h_bar**3
    h3_ip = (jnp.roll(h3, -1, axis=1) + h3) * 0.5  # i + 1/2
    h3_im = (jnp.roll(h3,  1, axis=1) + h3) * 0.5  # i - 1/2
    h3_jp = (jnp.roll(h3, -1, axis=0) + h3) * 0.5  # j + 1/2
    h3_jm = (jnp.roll(h3,  1, axis=0) + h3) * 0.5  # j - 1/2
    
    # Gradients of p at mid-points
    dp_dx_ip = (jnp.roll(p_bar, -1, axis=1) - p_bar) / dx
    dp_dx_im = (p_bar - jnp.roll(p_bar,  1, axis=1)) / dx
    dp_dy_jp = (jnp.roll(p_bar, -1, axis=0) - p_bar) / dx
    dp_dy_jm = (p_bar - jnp.roll(p_bar,  1, axis=0)) / dx
    
    # Fluxes
    flux_x = (h3_ip * dp_dx_ip - h3_im * dp_dx_im) / dx
    flux_y = (h3_jp * dp_dy_jp - h3_jm * dp_dy_jm) / dx
    
    poiseuille_term = phys_cfg.beta * (flux_x + flux_y)
    
    # --- 2. Squeeze Term: dh/dt ---
    squeeze_term = (h_bar - h_bar_old) / dt_bar
    
    # --- 3. Couette Term: U_avg * Grad(h) ---
    # If U_wall is fixed (0) and indenter moves (U), U_avg = U/2.
    u_vec = phys_cfg.U_wall # This is the full velocity vector of the moving surface
    
    # Central difference for Grad(h)
    dh_dx = (jnp.roll(h_bar, -1, axis=1) - jnp.roll(h_bar, 1, axis=1)) / (2.0 * dx)
    dh_dy = (jnp.roll(h_bar, -1, axis=0) - jnp.roll(h_bar, 1, axis=0)) / (2.0 * dx)
    
    # Apply 0.5 factor for the average fluid velocity
    couette_term = 0.5 * (u_vec[0] * dh_dx + u_vec[1] * dh_dy)
    
    # --- 4. Total Residual ---
    residual = poiseuille_term - squeeze_term - couette_term

    residual = residual * dt_bar**3  # Scale by dt_bar for numerical stability
    
    # --- 5. Boundary Conditions ---
    # Dirichlet BC: p = 0 at boundaries.
    # We replace the Reynolds residual at the edges with the equation "p - 0 = 0"
    residual = residual.at[0, :].set(p_bar[0, :])
    residual = residual.at[-1, :].set(p_bar[-1, :])
    residual = residual.at[:, 0].set(p_bar[:, 0])
    residual = residual.at[:, -1].set(p_bar[:, -1])
    
    return residual