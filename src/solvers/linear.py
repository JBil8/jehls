import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab
from src.physics.residuals import apply_linear_operator, build_rhs

@jax.jit
def solve_pressure(p_guess: jnp.ndarray, w_old: jnp.ndarray, h_old: jnp.ndarray, 
                   V_new: float, K_fft: jnp.ndarray, dt: float, dx: float, 
                   stokes: float, E_star: float, tol: float = 1e-5, maxiter: int = 50):
    """
    Solves the linear semi-implicit Reynolds equation using BiCGSTAB.
    Bypasses cuSolver entirely to prevent singular matrix hard-crashes on H100 GPUs.
    """
    # 1. Build the known right-hand side vector
    b = build_rhs(w_old, V_new, dt)
    
    # 2. Define the linear operator closure
    def A_op(p):
        return apply_linear_operator(p, h_old, K_fft, dt, dx, stokes, E_star)
    
    # 3. Execute matrix-free BiCGSTAB
    p_new, info = bicgstab(A_op, b, x0=p_guess, tol=tol, maxiter=maxiter)
    
    # 4. Apply cavitation boundary condition
    p_new = jnp.maximum(p_new, 0.0)
    
    return p_new, info