import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab
from src.physics.residuals import apply_linear_operator, build_rhs

@jax.jit
def solve_pressure(p_guess: jnp.ndarray, w_old: jnp.ndarray, h_old: jnp.ndarray, 
                   V_new: float, K_fft: jnp.ndarray, dt: float, dx: float, 
                   stokes: float, E_star: float, tol: float = 1e-5, maxiter: int = 500):
    
    # Build the known right-hand side vector
    b = build_rhs(w_old, V_new, dt)
    
    # Define the linear operator closure
    def A_op(p):
        return apply_linear_operator(p, h_old, K_fft, dt, dx, stokes, E_star)
        
    # Construct the diagonal preconditioner (Jacobi)
    # We ignore the elastic diagonal.
    D = dt * stokes * (4.0 * h_old**3) / (dx**2)
    
    # Define the Preconditioner closure (M^-1 * x)
    def M_op(x):
        safe_D = jnp.where(jnp.abs(D) < 1e-12, 1.0, D)
        return x / safe_D
    
    # Execute matrix-free BiCGSTAB with preconditioner
    p_new, info = bicgstab(A_op, b, x0=p_guess, tol=tol, maxiter=maxiter, M=M_op)
    
    return p_new, info