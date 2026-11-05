import jax
import jax.numpy as jnp
import numpy as np

from src.physics.elasticity import compute_deformation, precompute_elastic_kernels
from src.physics.lubrication import restrict_conductivity
from src.solvers.linear import (
    adaptive_elastic_weight,
    apply_fluid_operator,
    build_dense_elastic_matrix,
    build_dense_fluid_matrix,
    prolongate_correction,
    resolve_elastic_weight,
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

    # Prolongation restores the fine grid (piecewise-constant adjoint shape)
    e_fine = prolongate_correction(r_coarse)
    assert e_fine.shape == (4, 4)
    np.testing.assert_allclose(e_fine[0:2, 0:2], 5.0)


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
    h_hierarchy = (h,) + tuple(jnp.cbrt(jnp.maximum(h3, 0.0)) for h3 in (h3_1, h3_2))

    max_levels = len(h_hierarchy)

    N_coarsest = N // (2 ** (max_levels - 1))
    k_fft_coarsest = precompute_elastic_kernels(
        N_coarsest, dx * (2 ** (max_levels - 1))
    )

    h3_coarsest = h3_2
    dx_coarsest = dx * (2 ** (max_levels - 1))

    dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, N_coarsest)
    dense_fluid_matrix = build_dense_fluid_matrix(h3_coarsest, dx_coarsest, dt, stokes)

    A_dense = dense_elastic_matrix + dense_fluid_matrix

    # Pre-factorize the matrix for O(N^2) back-substitution
    A_cho_mat, _ = jax.scipy.linalg.cho_factor(A_dense)

    # Execute the unrolled JAX function with the extracted array
    e_out = jax.jit(v_cycle, static_argnames=["level", "max_levels"])(
        r,
        h_hierarchy,
        A_cho_mat,
        dt,
        dx,
        stokes,
        level=0,
        max_levels=max_levels,
    )

    assert e_out.shape == (N, N)
    assert not jnp.isnan(e_out).any()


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


def test_adaptive_elastic_weight():
    """Empirical smoother K_00 weight: 1.0 at N <= 256 (legacy, clamped),
    +0.5 per refinement octant beyond; explicit overrides pass through."""
    assert adaptive_elastic_weight(256) == 1.0
    assert adaptive_elastic_weight(512) == 1.5
    assert adaptive_elastic_weight(1024) == 2.0
    assert adaptive_elastic_weight(4096) == 3.0
    assert adaptive_elastic_weight(128) == 1.0  # clamped, never below 1.0

    assert resolve_elastic_weight(None, 1024) == 2.0
    assert resolve_elastic_weight(None, 128) == 1.0
    assert resolve_elastic_weight(1.75, 1024) == 1.75


def test_v_cycle_k00_weight():
    """k00_weight scales only the smoother's elastic diagonal: the default
    1.0 is the exact diagonal (legacy), a different weight changes the
    preconditioner action while staying finite."""
    N = 64
    r = jnp.ones((N, N))
    h = jnp.ones((N, N)) * 2.0
    dx = 1.0 / N
    dt, stokes = 1e-3, 1.0

    h3_fine = h**3
    h3_1 = restrict_conductivity(h3_fine)
    h3_2 = restrict_conductivity(h3_1)
    h_hierarchy = (h,) + tuple(jnp.cbrt(jnp.maximum(h3, 0.0)) for h3 in (h3_1, h3_2))
    max_levels = len(h_hierarchy)

    N_coarsest = N // (2 ** (max_levels - 1))
    k_fft_coarsest = precompute_elastic_kernels(
        N_coarsest, dx * (2 ** (max_levels - 1))
    )
    dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, N_coarsest)
    dense_fluid_matrix = build_dense_fluid_matrix(
        h3_2, dx * (2 ** (max_levels - 1)), dt, stokes
    )
    A_dense = dense_elastic_matrix + dense_fluid_matrix
    A_cho_mat, _ = jax.scipy.linalg.cho_factor(A_dense)

    e_base = jax.jit(v_cycle, static_argnames=["level", "max_levels"])(
        r, h_hierarchy, A_cho_mat, dt, dx, stokes, level=0, max_levels=max_levels
    )
    e_w = jax.jit(v_cycle, static_argnames=["level", "max_levels"])(
        r,
        h_hierarchy,
        A_cho_mat,
        dt,
        dx,
        stokes,
        level=0,
        max_levels=max_levels,
        k00_weight=2.0,
    )

    assert not jnp.isnan(e_w).any()
    assert not np.allclose(np.asarray(e_base), np.asarray(e_w))
