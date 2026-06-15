import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab
from src.physics.residuals import apply_linear_operator, build_rhs
from functools import partial

@jax.jit
def compute_jacobi_preconditioner(h_old: jnp.ndarray, dt: float, dx: float, stokes: float, E_star: float) -> jnp.ndarray:
    """
    Computes the diagonal of the linear operator for use as a Jacobi preconditioner.
    """
    
    # Analytical center-node coefficient for Boussinesq Elasticity (strictly positive)
    K_00 = (4.0 * dx / (jnp.pi * E_star)) * jnp.log(1.0 + jnp.sqrt(2.0))

    # Reynolds diagonal component
    reynolds_diag = dt * stokes * (4.0 * h_old**3) / (dx**2)

    return K_00 + reynolds_diag

@partial(jax.jit, static_argnames=['maxiter', 'enable_sliding', 'prescribe_load'])
def solve_pressure(p_guess: jnp.ndarray, w_old: jnp.ndarray, h_old: jnp.ndarray, 
                   V_guess: float, beta: float, K_fft: jnp.ndarray, dt: float, dx: float, 
                   stokes: float, E_star: float, 
                   enable_sliding: bool, prescribe_load: bool, target_load: float = 1.0,
                   tol: float = 1e-6, maxiter: int = 500):
    
    D = compute_jacobi_preconditioner(h_old, dt, dx, stokes, E_star)

    def A_op(p):
        return apply_linear_operator(p, h_old, K_fft, dt, dx, stokes, E_star)
        
    def M_op(x):
        return x / D

    solver_kwargs = dict(x0=p_guess, tol=tol, maxiter=maxiter, M=M_op)

    if prescribe_load:
        # =================================================================
        # TRIBOLOGY MODE: Linear Superposition 
        # =================================================================
        # Base pressure (Static gap, V = 0)
        b0 = build_rhs(w_old, 0.0, dt, h_old=h_old, dx=dx, beta=beta, enable_sliding=enable_sliding)
        # JAX sparse solvers don't currently support return_info=True directly in the public API 
        # for all backends in exactly the same way SciPy does. We must compute it manually.
        p0, info0 = bicgstab(A_op, b0, **solver_kwargs)
        
        bV = -dt * jnp.ones_like(h_old)
        pV, infoV = bicgstab(A_op, bV, x0=jnp.zeros_like(p_guess), tol=tol, maxiter=maxiter, M=M_op)
        
        load0 = jnp.sum(p0) * (dx * dx)
        loadV = jnp.sum(pV) * (dx * dx)
        
        V_new = (target_load - load0) / loadV
        p_new = p0 + V_new * pV
        
        # Manually compute the final residual norm of the superposed solution
        # L(p) = b_total
        b_total = build_rhs(w_old, V_new, dt, h_old=h_old, dx=dx, beta=beta, enable_sliding=enable_sliding)
        residual_vec = b_total - A_op(p_new)
        final_residual = jnp.linalg.norm(residual_vec)
        
    else:
        # =================================================================
        # IMPACT MODE: Standard Kinematic Solve
        # =================================================================
        b = build_rhs(w_old, V_guess, dt, h_old=h_old, dx=dx, beta=beta, enable_sliding=enable_sliding)
        p_new, info = bicgstab(A_op, b, **solver_kwargs)
        V_new = V_guess
        
        residual_vec = b - A_op(p_new)
        final_residual = jnp.linalg.norm(residual_vec)

    # cavitation prevention: enforce non-negativity of pressure field 
    # p_new = jnp.maximum(p_new, 0.0)
    
    return p_new, V_new, final_residual