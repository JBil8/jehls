import jax
import jax.numpy as jnp
import jax.scipy.sparse.linalg as jsp_linalg

# Import your actual operators here
from src.solvers.linear import compute_jacobi_preconditioner
from src.physics.elasticity import precompute_elastic_kernels
from src.physics.residuals import apply_linear_operator

def test_preconditioner_efficiency():
    # Grid Setup (Keep it small for fast CI/CD testing)
    N = 256
    L = 2.0
    dx = L / N
    x = jnp.linspace(-L/2, L/2, N, endpoint=False) + dx/2
    X, Y = jnp.meshgrid(x, x, indexing='ij')

    # Physics & Geometry
    dt = 0.001
    St = 1000.0
    E_star = 1.0
    V = -1.0
    D = 0.1
    c = 0.5
    alpha = 0.5 # Axisymmetric
    
    K_fft = precompute_elastic_kernels(N, dx)
    
    # The True Physical Gap and Pressure
    R = jnp.sqrt(X**2 + (alpha*Y)**2)
    h_old = D + c * (R**2)
    
    # The exact analytical closed-form solution for rigid squeeze
    p_exact = -V / (4.0 * c * St * (1.0 + alpha**2) * (h_old**2))

    # Construct Operators
    def lin_op(p):
        return apply_linear_operator(p, h_old, K_fft, dt, dx, St, E_star)
    
    b_true = lin_op(p_exact)

    M_diag = compute_jacobi_preconditioner(h_old, dt, dx, St, E_star)
    M_inv = lambda x: x / M_diag

    # Iteration Starvation
    # Force the solvers to stop early to expose the difference in convergence rate
    restricted_iter = 1000
    
    p_unprec, _ = jsp_linalg.bicgstab(
        lin_op, b_true, maxiter=restricted_iter, tol=1e-6
    )
    
    p_prec, _ = jsp_linalg.bicgstab(
        lin_op, b_true, M=M_inv, maxiter=restricted_iter, tol=1e-6
    )

    # Verification
    err_unprec = jnp.linalg.norm(p_unprec - p_exact)
    err_prec = jnp.linalg.norm(p_prec - p_exact)

    print(f"Error Unpreconditioned: {err_unprec:.8f}")
    print(f"Error Preconditioned:   {err_prec:.8f}")

    res_vec_unprec = b_true - lin_op(p_unprec)
    res_vec_prec = b_true - lin_op(p_prec)

    # 3. Calculate Relative Residual Norms
    b_norm = jnp.linalg.norm(b_true)
    
    rel_res_unprec = jnp.linalg.norm(res_vec_unprec) / b_norm
    rel_res_prec = jnp.linalg.norm(res_vec_prec) / b_norm

    print(f"Unpreconditioned Relative Residual: {rel_res_unprec:.2e}")
    print(f"Preconditioned Relative Residual:   {rel_res_prec:.2e}")

    # The preconditioner must drastically reduce the error within the same step count
    assert err_prec < err_unprec
    
    # Ensure the solver did not undergo a catastrophic breakdown (NaN)
    assert not jnp.isnan(err_prec)