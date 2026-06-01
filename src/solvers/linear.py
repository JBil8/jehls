import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres
from src.physics.residuals import apply_linear_operator, build_rhs

@jax.jit
def solve_pressure(p_guess: jnp.ndarray, w_old: jnp.ndarray, h_old: jnp.ndarray, 
                   V_new: float, K_fft: jnp.ndarray, dt: float, dx: float, 
                   stokes: float, E_star: float, tol: float = 1e-6, maxiter: int = 50):
    """
    Solves the linear semi-implicit Reynolds equation using GMRES.
    """
    # Build the known right-hand side vector
    b = build_rhs(w_old, V_new, dt)
    
    # Define the linear operator closure for JAX GMRES
    def A_op(p):
        return apply_linear_operator(p, h_old, K_fft, dt, dx, stokes, E_star)
    
    # Execute matrix-free GMRES
    p_new, info = gmres(A_op, b, x0=p_guess, tol=tol, restart=20, maxiter=maxiter)
    
    # # Apply cavitation boundary condition (Reynolds/Gumbel)
    # # Pressure in a thin film cannot drop below the vapor pressure (assumed 0 here)
    # p_new = jnp.maximum(p_new, 0.0)
    
    return p_new, info