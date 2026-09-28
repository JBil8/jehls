import jax
import jax.numpy as jnp
import jax.scipy.sparse.linalg as jsp_linalg
import numpy as np

from src.physics.elasticity import compute_deformation, precompute_elastic_kernels
from src.physics.lubrication import restrict_conductivity
from src.physics.residuals import apply_linear_operator
from src.solvers.linear import (
    apply_fluid_operator,
    build_dense_elastic_matrix,
    build_dense_fluid_matrix,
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
    dt = 1e-3
    stokes = 1.0

    # Build 3-level hierarchy: 64, 32, 16
    h3_fine = h**3
    h3_1 = restrict_conductivity(h3_fine)
    h3_2 = restrict_conductivity(h3_1)
    hierarchy = (h3_fine, h3_1, h3_2)

    max_levels = len(hierarchy)

    # Build the corresponding elastic kernel hierarchy
    k_fft_hierarchy = tuple(
        precompute_elastic_kernels(N // (2**i), dx * (2**i)) for i in range(3)
    )

    N_coarsest = N // (2 ** (max_levels - 1))
    k_fft_coarsest = k_fft_hierarchy[-1]

    h3_coarsest = hierarchy[-1]
    dx_coarsest = dx * (2 ** (max_levels - 1))

    dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, N_coarsest)
    dense_fluid_matrix = build_dense_fluid_matrix(h3_coarsest, dx_coarsest, dt, stokes)

    A_dense = dense_elastic_matrix + dense_fluid_matrix

    # Pre-factorize the matrix for O(N^2) back-substitution
    A_cho_mat, _ = jax.scipy.linalg.cho_factor(A_dense)

    # Execute the unrolled JAX function with the extracted array
    e_out = jax.jit(v_cycle, static_argnames=["level", "max_levels"])(
        r,
        hierarchy,
        k_fft_hierarchy,
        A_cho_mat,
        dt,
        dx,
        stokes,
        level=0,
        max_levels=max_levels,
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


def test_dense_matrix_assembly():
    """
    Validates that the vmap-over-identity trick correctly extracts the exact
    dense operator matrices for both the fluid and elastic solvers.
    """
    N = 32
    N_sq = N * N
    dx = 4.0 / N
    dt = 1e-3
    stokes = 100.0

    key = jax.random.PRNGKey(0)
    # Generate arbitrary valid physical states
    p_test = jax.random.normal(key, (N, N))
    h_test = jax.random.uniform(key, (N, N), minval=0.1, maxval=1.0)
    h3_test = h_test**3

    # ==========================================
    # 1. Test Fluid Matrix Assembly
    # ==========================================
    def apply_fluid_flat(p_flat):
        p_2d = p_flat.reshape((N, N))
        div = apply_fluid_operator(p_2d, h3_test, dx)
        return (-dt * stokes * div).flatten()

    # Matrix-free evaluation
    res_fluid_free = apply_fluid_flat(p_test.flatten())

    # Dense matrix extraction (vmap over eye extracts columns into rows; the
    # transpose recovers the matrix)
    dense_fluid_matrix = jax.vmap(apply_fluid_flat)(jnp.eye(N_sq)).T
    res_fluid_dense = dense_fluid_matrix @ p_test.flatten()

    np.testing.assert_allclose(
        res_fluid_free,
        res_fluid_dense,
        atol=1e-12,
        rtol=1e-12,
        err_msg="Fluid matrix assembly mismatch.",
    )

    # Direct stencil-scatter assembly must match the vmap-over-identity extraction
    dense_fluid_direct = build_dense_fluid_matrix(h3_test, dx, dt, stokes)
    np.testing.assert_allclose(
        dense_fluid_direct,
        dense_fluid_matrix,
        atol=1e-12,
        rtol=1e-12,
        err_msg="Direct fluid stencil assembly mismatch.",
    )

    # ==========================================
    # 2. Test Elastic Matrix Assembly
    # ==========================================
    k_fft = precompute_elastic_kernels(N, dx)

    def apply_elastic_flat(p_flat):
        p_2d = p_flat.reshape((N, N))
        return compute_deformation(p_2d, k_fft).flatten()

    # Matrix-free evaluation
    res_elastic_free = apply_elastic_flat(p_test.flatten())

    # Dense matrix extraction
    dense_elastic_matrix = jax.vmap(apply_elastic_flat)(jnp.eye(N_sq)).T
    res_elastic_dense = dense_elastic_matrix @ p_test.flatten()

    np.testing.assert_allclose(
        res_elastic_free,
        res_elastic_dense,
        atol=1e-12,
        rtol=1e-12,
        err_msg="Elastic matrix assembly mismatch.",
    )
