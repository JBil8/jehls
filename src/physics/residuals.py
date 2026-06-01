import jax.numpy as jnp
from jax import jit
from src.physics.elasticity import compute_deformation
from src.physics.lubrication import reynolds_divergence

@jit
def apply_linear_operator(p: jnp.ndarray, h_old: jnp.ndarray, K_fft: jnp.ndarray, 
                          dt: float, dx: float, stokes: float, E_star: float) -> jnp.ndarray:
    """
    Computes the action of the semi-implicit Jacobian on the pressure field p.
    L(p) = -w(p) - dt * St * ∇·(h_old³ ∇p)
    """
    # 1. Compute elastic deformation for the trial pressure
    w_p = compute_deformation(p, K_fft, E_star) 
    
    # 2. Compute conservative finite volume divergence
    div_p = reynolds_divergence(p, h_old, dx)
    
    # 3. Assemble the linear operator
    return -w_p - dt * stokes * div_p

@jit
def build_rhs(w_old: jnp.ndarray, V_new: float, dt: float) -> jnp.ndarray:
    """
    Builds the known right-hand side vector for the semi-implicit GMRES solve.
    b = -w_old - V_new * dt
    """
    return -w_old - V_new * dt