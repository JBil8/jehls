import jax.numpy as jnp
from jax import jit
from functools import partial
from src.physics.elasticity import compute_deformation
from src.physics.lubrication import reynolds_divergence, compute_couette_term

@jit
def apply_linear_operator(p: jnp.ndarray, h_old: jnp.ndarray, K_fft: jnp.ndarray, 
                          dt: float, dx: float, stokes: float, E_star: float) -> jnp.ndarray:
    """
    Computes the action of the semi-implicit Jacobian on the pressure field p.
    L(p) = -w(p) - dt * St * div(h_old³ grad(p))
    """
    # Compute elastic deformation for the trial pressure
    w_p = compute_deformation(p, K_fft, E_star) 
    
    # Compute conservative finite volume divergence
    div_p = reynolds_divergence(p, h_old, dx)
    
    # Assemble the linear operator
    return w_p - dt * stokes * div_p

@partial(jit, static_argnames=['enable_sliding'])
def build_rhs(w_old: jnp.ndarray, V_new: float, dt: float,
              h_old: jnp.ndarray = None, dx: float = 1.0, 
              beta: float = 0.0, enable_sliding: bool = False) -> jnp.ndarray:
    """
    Builds the known right-hand side vector for the semi-implicit GMRES solve.
    Includes the explicit Couette flow term if sliding is enabled.
    """
    # Base normal squeeze kinematics
    rhs = w_old - V_new * dt
    
    # Explicit Couette term: subtract (dt * (beta/2) * dh/dx)
    if enable_sliding:
        couette = compute_couette_term(h_old, dx, beta)
        rhs -= dt * couette
        
    return rhs