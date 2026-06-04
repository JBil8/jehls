import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab
from src.physics.residuals import apply_linear_operator, build_rhs

@jax.jit
def solve_pressure(p_guess: jnp.ndarray, w_old: jnp.ndarray, h_old: jnp.ndarray, 
                   V_new: float, K_fft: jnp.ndarray, dt: float, dx: float, 
                   stokes: float, E_star: float, tol: float = 1e-6, maxiter: int = 500):
    
    b = build_rhs(w_old, V_new, dt)
    
    def A_op(p):
        return apply_linear_operator(p, h_old, K_fft, dt, dx, stokes, E_star)
        
    # 1. Analytical center-node coefficient for Boussinesq Elasticity (strictly positive)
    K_00 = (2.0 * dx / (jnp.pi * E_star)) * jnp.log(1.0 + jnp.sqrt(2.0))
    
    # 2. Reynolds diagonal component (strictly positive)
    reynolds_diag = dt * stokes * (4.0 * h_old**3) / (dx**2)
    
    # 3. Natural Jacobi Preconditioner
    D = K_00 + reynolds_diag
    
    def M_op(x):
        return x / D
    
    p_new, info = bicgstab(A_op, b, x0=p_guess, tol=tol, maxiter=maxiter, M=M_op)

    # cavitation prevention: enforce non-negativity of pressure field 
    # p_new = jnp.maximum(p_new, 0.0)
    
    return p_new, info