import jax
import jax.numpy as jnp
import jax.scipy.sparse.linalg as jsp_linalg
import numpy as np

from src.physics.elasticity import precompute_elastic_kernels
from src.physics.lubrication import restrict_conductivity
from src.physics.residuals import apply_linear_operator
from src.solvers.linear import (
    compute_jacobi_preconditioner,
    prolongate_correction,
    restrict_residual,
    v_cycle,
)


def test_harmonic_mean_restriction():
    # Construct a 4x4 h^3 array with a known bottleneck
    # Block 1 (top-left) has extreme bottleneck: h3 = 1 and 100
    # Harmonic mean of (1, 100, 100, 100)
    # 1/h3 = (1 + 0.01 + 0.01 + 0.01) = 1.03
    # HM = 4 / 1.03 = 3.883495
    h3_fine = np.full((4, 4), 100.0)
    h3_fine[0, 0] = 1.0

    # Block 2 (bottom-right) is uniform: h3 = 10.0
    h3_fine[2:, 2:] = 10.0

    h3_coarse = restrict_conductivity(jnp.array(h3_fine))

    assert h3_coarse.shape == (2, 2)
    np.testing.assert_allclose(h3_coarse[0, 0], 3.883495, rtol=1e-5)
    np.testing.assert_allclose(h3_coarse[1, 1], 10.0, rtol=1e-5)


def test_residual_restriction():
    r_fine = np.ones((4, 4))
    r_fine[0:2, 0:2] = 5.0

    r_coarse = restrict_residual(jnp.array(r_fine))

    assert r_coarse.shape == (2, 2)
    np.testing.assert_allclose(r_coarse[0, 0], 5.0)
    np.testing.assert_allclose(r_coarse[1, 1], 1.0)


def test_prolongation_shape():
    e_coarse = jnp.ones((16, 16))
    e_fine = prolongate_correction(e_coarse)
    assert e_fine.shape == (32, 32)


def test_v_cycle_execution():
    N = 64
    r = jnp.ones((N, N))
    h = jnp.ones((N, N)) * 2.0
    dx = 1.0 / N

    # Build 3-level hierarchy: 64, 32, 16
    h3_fine = h**3
    h3_1 = restrict_conductivity(h3_fine)
    h3_2 = restrict_conductivity(h3_1)
    hierarchy = (h3_fine, h3_1, h3_2)

    # Build the corresponding elastic kernel hierarchy
    k_fft_hierarchy = tuple(
        precompute_elastic_kernels(N // (2**i), dx * (2**i)) for i in range(3)
    )

    dt = 1e-3
    stokes = 1.0

    # Execute the unrolled JAX function with the new argument
    e_out = jax.jit(v_cycle, static_argnames=["level", "max_levels"])(
        r, hierarchy, k_fft_hierarchy, dt, dx, stokes, level=0, max_levels=3
    )

    assert e_out.shape == (N, N)
    assert not jnp.isnan(e_out).any()


def test_preconditioner_efficiency():
    # Grid Setup (Keep it small for fast CI/CD testing)
    N = 256
    L = 2.0
    dx = L / N
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    # Physics & Geometry
    dt = 0.001
    St = 1000.0
    V = -1.0
    D = 0.1
    alpha = 0.5  # Axisymmetric

    k_fft = precompute_elastic_kernels(N, dx)

    # The True Physical Gap and Pressure
    R = jnp.sqrt(X**2 + (alpha * Y) ** 2)
    h_old = D + 0.5 * (R**2)

    # The exact analytical closed-form solution for rigid squeeze
    p_exact = -V / (4.0 * 0.5 * St * (1.0 + alpha**2) * (h_old**2))

    # Construct Operators
    def lin_op(p):
        return apply_linear_operator(p, h_old, k_fft, dt, dx, St)

    b_true = lin_op(p_exact)

    M_diag = compute_jacobi_preconditioner(h_old, dt, dx, St)

    def M_inv(x):
        return x / M_diag

    # Iteration Starvation
    # Force the solvers to stop early to expose the difference in convergence rate
    restricted_iter = 1000

    p_unprec, _ = jsp_linalg.cg(lin_op, b_true, maxiter=restricted_iter, tol=1e-6)

    p_prec, _ = jsp_linalg.cg(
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
