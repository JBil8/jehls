import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy import testing as npt

from config import GridConfig, IntegrationScheme, PhysicsConfig
from src.physics.elasticity import (
    boussinesq_cell_k0,
    boussinesq_cell_k10,
    boussinesq_detail_k,
    compute_deformation,
    precompute_elastic_kernels,
)
from src.physics.lubrication import restrict_conductivity
from src.solvers.linear import (
    apply_fluid_operator,
    build_dense_elastic_matrix,
    build_dense_fluid_matrix,
    compute_fluid_diagonal_from_h,
    haar_level_pred,
    jacobi_smooth,
    prolongate_correction,
    restrict_residual,
    solve_pressure,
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

    # All-legacy dispatch (uniform gap: fluid-dominated at every level)
    k_el, k00 = _level_stiffnesses(h_hierarchy, dx)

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
        haar_hierarchy=(False, False),
        k_el_hierarchy=k_el,
        k00_hierarchy=k00,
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


def test_v_cycle_k00_weight():
    """Scaling the legacy K_00 hierarchy off the exact diagonal (2.0x
    boussinesq_cell_k0) changes only the smoother's elastic stiffness and
    with it the preconditioner action, while staying finite. The weight is
    carried by the k00_hierarchy tuple since the per-level dispatch replaced
    the scalar k00_weight argument."""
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

    k_el, k00 = _level_stiffnesses(h_hierarchy, dx)

    e_base = jax.jit(v_cycle, static_argnames=["level", "max_levels"])(
        r,
        h_hierarchy,
        A_cho_mat,
        dt,
        dx,
        stokes,
        level=0,
        max_levels=max_levels,
        haar_hierarchy=(False, False),
        k_el_hierarchy=k_el,
        k00_hierarchy=k00,
    )
    k00_scaled = tuple(2.0 * k for k in k00)
    e_w = jax.jit(v_cycle, static_argnames=["level", "max_levels"])(
        r,
        h_hierarchy,
        A_cho_mat,
        dt,
        dx,
        stokes,
        level=0,
        max_levels=max_levels,
        haar_hierarchy=(False, False),
        k_el_hierarchy=k_el,
        k00_hierarchy=k00_scaled,
    )

    assert not jnp.isnan(e_w).any()
    assert not np.allclose(np.asarray(e_base), np.asarray(e_w))


# ============================================================================
# Haar detail-split smoother / intermediate operator (dispatch haar branch)
# ============================================================================


def test_boussinesq_detail_constants():
    """Haar detail stiffness from the exact Love corner combination:
    (2/pi^2)*(K00_raw - K10_raw) per unit dx, linear in the level spacing."""
    dx = 1e-3
    assert float(boussinesq_cell_k10(dx)) == pytest.approx(1.0380497359 * dx, rel=1e-9)
    assert float(boussinesq_detail_k(dx)) == pytest.approx(0.5040616647 * dx, rel=1e-9)
    # self-influence dominates the edge-neighbor influence: positive stiffness
    assert float(boussinesq_detail_k(dx)) > 0.0
    # linear scaling with the level spacing dx_l = 2^l * dx
    assert float(boussinesq_detail_k(4.0 * dx)) == pytest.approx(
        4.0 * float(boussinesq_detail_k(dx)), rel=1e-12
    )


def test_haar_projectors():
    """Q = I - P R is a symmetric orthogonal projector onto the zero-block-mean
    detail subspace; Pi = P R is its orthogonal complement (the existing
    restriction/prolongation pair already satisfies R^T = P/4)."""
    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    v = jax.random.normal(k1, (16, 16))
    u = jax.random.normal(k2, (16, 16))

    def block(x):
        return prolongate_correction(restrict_residual(x))

    Pi_v = block(v)
    Q_v = v - Pi_v

    # R Q = 0: restricting a detail vector gives zero
    np.testing.assert_allclose(np.asarray(restrict_residual(Q_v)), 0.0, atol=1e-14)
    # Q Pi = 0 (equivalently Pi idempotent): re-projecting the block-mean
    # component reproduces it exactly
    np.testing.assert_allclose(np.asarray(Pi_v - block(Pi_v)), 0.0, atol=1e-14)
    # the two subspaces are orthogonal: <Pi v, Q v> = 0
    assert float(jnp.sum(Pi_v * Q_v)) == pytest.approx(0.0, abs=1e-12)
    # symmetric w.r.t. the Euclidean inner product
    assert float(jnp.sum(u * Q_v)) == pytest.approx(
        float(jnp.sum(v * (u - block(u)))), rel=1e-12, abs=1e-12
    )
    assert float(jnp.sum(u * Pi_v)) == pytest.approx(
        float(jnp.sum(v * block(u))), rel=1e-12, abs=1e-12
    )


def _deep_pocket_gap(N: int, dx: float) -> jnp.ndarray:
    """Gap spanning the fluid-dominated bulk and an elasticity-dominated
    deep pocket (h_min ~ 1e-4)."""
    coords = (jnp.arange(N) - N // 2) * dx
    X, Y = jnp.meshgrid(coords, coords, indexing="ij")
    return jnp.clip(0.5 - 0.4999 * jnp.exp(-(X**2 + Y**2) / 0.01), 1e-4, None)


def _level_stiffnesses(h_hierarchy: tuple, dx: float) -> tuple:
    """Per-level smoother stiffnesses over the intermediate levels (the
    coarsest level uses the Cholesky solve), mirroring solve_pressure's
    construction: Haar detail stiffness and legacy K_00 self-influence."""
    n_intermediate = len(h_hierarchy) - 1
    k_el = tuple(boussinesq_detail_k(dx * (2**lvl)) for lvl in range(n_intermediate))
    k00 = tuple(boussinesq_cell_k0(dx * (2**lvl)) for lvl in range(n_intermediate))
    return k_el, k00


def _make_cycle_arrays(N: int, h: jnp.ndarray, dt: float, stokes: float):
    """3-level V-cycle data (h hierarchy + factorized coarsest operator)."""
    dx = 1.0 / N
    h3_fine = h**3
    h3_1 = restrict_conductivity(h3_fine)
    h3_2 = restrict_conductivity(h3_1)
    h_hierarchy = (h,) + tuple(jnp.cbrt(jnp.maximum(h3, 0.0)) for h3 in (h3_1, h3_2))
    N_coarsest = N // 4
    k_fft_coarsest = precompute_elastic_kernels(N_coarsest, dx * 4.0)
    dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, N_coarsest)
    dense_fluid_matrix = build_dense_fluid_matrix(h3_2, dx * 4.0, dt, stokes)
    A_dense = dense_elastic_matrix + dense_fluid_matrix
    A_cho_mat, _ = jax.scipy.linalg.cho_factor(A_dense)
    return h_hierarchy, A_cho_mat, dx


def test_haar_w_detail_inverse_properties():
    """The Haar detail inverse W (single omega=1 sweep from e=0 maps r -> W r):
    exact zero 2x2-block-mean updates for ANY gap profile, annihilates
    block-constant fields, and D^(1/2) W D^(1/2) is the exact per-block
    orthogonal projector (eigenvalues {0, 1, 1, 1}) -- hence
    0 <= W <= D^-1 unconditionally, including strong within-block D contrast."""
    N = 16
    dx = 1.0 / N
    K_el = boussinesq_detail_k(dx)
    dt, stokes = 1e-3, 1000.0
    # Extreme within-block D contrast: 1000x checkerboard gap
    ii = jnp.arange(N)
    h = jnp.where((ii[:, None] + ii[None, :]) % 2 == 0, 1e-3, 1.0)

    def step(r):
        return jacobi_smooth(
            jnp.zeros((N, N)),
            r,
            h,
            dt,
            dx,
            stokes,
            K_el,
            jnp.array([1.0]),
            haar=True,
        )

    eye = jnp.eye(N * N)
    cols = jax.vmap(lambda v: step(v.reshape(N, N)).reshape(N * N))(eye)
    W_mat = cols.T  # column i = W e_i
    W_4d = np.asarray(W_mat).reshape(N, N, N, N)

    inv_D = (1.0 / (K_el + compute_fluid_diagonal_from_h(h, dt, dx, stokes))).reshape(
        -1
    )

    # 1) R W = 0: block means of every update vanish exactly
    RW = W_4d.reshape(N // 2, 2, N // 2, 2, N * N).mean(axis=(1, 3))
    np.testing.assert_allclose(RW, 0.0, atol=1e-13 / float(inv_D.min()))

    # 2) W P = 0: block-constant fields are annihilated
    key = jax.random.PRNGKey(0)
    c_coarse = jax.random.normal(key, (N // 2, N // 2))
    WP = np.asarray(step(prolongate_correction(c_coarse)))
    np.testing.assert_allclose(WP, 0.0, atol=1e-13 / float(inv_D.min()))

    # 3) D^(1/2) W D^(1/2) is the per-block orthogonal projector: eigenvalues
    #    are exactly N^2/4 zeros followed by 3 N^2/4 ones
    d_half = 1.0 / jnp.sqrt(inv_D)
    B = np.asarray(d_half[:, None] * W_mat * d_half[None, :])
    np.testing.assert_allclose(B, B.T, rtol=1e-10, atol=1e-13)
    eig = np.sort(np.linalg.eigvalsh(B))
    expected = np.concatenate([np.zeros(N * N // 4), np.ones(3 * N * N // 4)])
    np.testing.assert_allclose(eig, expected, atol=1e-10)


def test_v_cycle_haar_execution():
    """The Haar V-cycle executes finitely on a deep-pocket gap and differs
    from the legacy K_00 cycle (the detail split genuinely changes M^-1)."""
    N = 64
    h = _deep_pocket_gap(N, 1.0 / N)
    r = jnp.ones((N, N))
    dt, stokes = 1e-3, 1.0
    h_hierarchy, A_cho_mat, dx = _make_cycle_arrays(N, h, dt, stokes)
    k_el, k00 = _level_stiffnesses(h_hierarchy, dx)

    e_legacy = jax.jit(v_cycle, static_argnames=["level", "max_levels"])(
        r,
        h_hierarchy,
        A_cho_mat,
        dt,
        dx,
        stokes,
        level=0,
        max_levels=3,
        haar_hierarchy=(False, False),
        k_el_hierarchy=k_el,
        k00_hierarchy=k00,
    )
    e_haar = jax.jit(v_cycle, static_argnames=["level", "max_levels"])(
        r,
        h_hierarchy,
        A_cho_mat,
        dt,
        dx,
        stokes,
        level=0,
        max_levels=3,
        haar_hierarchy=(True, True),
        k_el_hierarchy=k_el,
        k00_hierarchy=k00,
    )

    assert not jnp.isnan(e_haar).any()
    assert not np.allclose(np.asarray(e_legacy), np.asarray(e_haar))


def test_v_cycle_symmetry_per_level_dispatch():
    """M^-1 (the full V-cycle) is symmetric positive semi-definite for any
    per-level dispatch assignment -- uniform legacy, uniform Haar, and the
    mixed hierarchies the runtime criterion can produce -- the property PCG
    requires of the preconditioner."""
    N = 16
    h = _deep_pocket_gap(N, 1.0 / N)
    dt, stokes = 1e-3, 1.0
    h_hierarchy, A_cho_mat, dx = _make_cycle_arrays(N, h, dt, stokes)
    k_el, k00 = _level_stiffnesses(h_hierarchy, dx)

    eye = jnp.eye(N * N)
    for haar_flags in [(False, False), (True, True), (True, False), (False, True)]:

        def cycle(v, haar_flags=haar_flags):
            return v_cycle(
                v.reshape(N, N),
                h_hierarchy,
                A_cho_mat,
                dt,
                dx,
                stokes,
                0,
                3,
                haar_flags,
                k_el,
                k00,
            ).reshape(N * N)

        cols = jax.vmap(cycle)(eye)
        M_mat = cols.T

        np.testing.assert_allclose(M_mat, M_mat.T, rtol=1e-9, atol=1e-12)
        assert float(jnp.linalg.eigvalsh(M_mat).min()) > -1e-12


def test_solve_pressure_haar_solution_invariance():
    """The per-level preconditioner dispatch is solution-preserving: forcing
    the Haar smoother at every level (large margin) vs the legacy K_00
    diagonal at every level (tiny margin) yields the same pressure within CG
    tolerance, and both converge."""
    N, L = 64, 2.0
    dx = L / N
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    h = jnp.clip(0.2 - 0.199 * jnp.exp(-(X**2 + Y**2) / 0.02), 1e-3, None)
    w_old = 0.01 * jnp.exp(-(X**2 + Y**2) / 0.05)
    k_fft = jnp.ones((2 * N, N + 1))  # constant unit kernel (cheap, linear)

    cfg = PhysicsConfig(
        scheme=IntegrationScheme.PRESCRIBED_KINEMATICS,
        stokes=100.0,
        prescribed_v=-0.5,
    )
    grid_cfg = GridConfig(N=N, L=L)

    def run(margin):
        p, _, _, _, iters, conv = solve_pressure(
            jnp.zeros_like(h),
            w_old,
            h,
            h,
            -0.5,
            k_fft,
            0.01,
            dx,
            cfg.stokes,
            0.0,
            cfg,
            grid_cfg,
            tol=1e-7,
            maxiter=1000,
            count_iterations=True,
            haar_margin=margin,
        )
        assert bool(conv)
        return p, int(iters[0])

    p_haar, n_haar = run(1e3)  # forces the Haar branch
    p_legacy, n_legacy = run(1e-6)  # forces the legacy branch

    assert n_haar > 0 and n_legacy > 0
    npt.assert_allclose(np.asarray(p_haar), np.asarray(p_legacy), atol=1e-6, rtol=1e-5)


# ============================================================================
# Per-solve regime dispatch (--haar_auto / --haar_margin)
# ============================================================================


def test_haar_level_pred():
    """The area dispatch predicate separates the fluid-dominated bulk
    (False) from a macroscopic elasticity-dominated patch (True), while a
    deep but microscopic pocket stays legacy: the patch must exceed a disk
    of radius r_contact (default 0.32, order-1 in contact units and hence
    independent of the domain size L). margin scales the h* mask depth."""
    N, L = 128, 4.0
    dx = L / N
    dt, stokes = 1e-3, 1000.0
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    R = jnp.sqrt(X**2 + Y**2)

    h_smooth = 0.05 + 0.5 * (X**2 + Y**2)  # center gap 0.05 >> h* = 0.028
    h_deep = _deep_pocket_gap(N, dx)  # h_min = 1e-4 << h*, masked radius ~0.035
    h_deep_disk = jnp.where(R < 0.5, 1e-4, 1.0)  # patch area pi*0.25 = 0.785

    assert not bool(haar_level_pred(h_smooth, dx, dt, stokes, 2.0))
    assert bool(haar_level_pred(h_deep_disk, dx, dt, stokes, 2.0))
    assert bool(haar_level_pred(h_deep_disk, dx, dt, stokes, 10.0))
    # Deep but microscopic: below the patch-radius threshold -> legacy.
    assert not bool(haar_level_pred(h_deep, dx, dt, stokes, 2.0))
    # A tiny r_contact admits microscopic pockets.
    assert bool(haar_level_pred(h_deep, dx, dt, stokes, 2.0, r_contact=0.01))

    # Boundary: uniform gap exactly at h* flips with the margin
    h_star = float(jnp.cbrt(boussinesq_cell_k0(dx) * dx**2 / (dt * stokes)))
    h_at = jnp.full((N, N), h_star)
    assert not bool(haar_level_pred(h_at, dx, dt, stokes, 0.5))
    assert bool(haar_level_pred(h_at, dx, dt, stokes, 2.0))


def test_solve_pressure_dispatch_selection():
    """The unconditional production dispatch selects the branch per solve:
    on an unambiguous deep pocket it runs Haar (fewer iterations), on a
    smooth state the legacy K_00 diagonal. Branch evidence is the iteration
    count (solutions agree within CG tolerance for any preconditioner)."""
    N, L = 64, 2.0
    dx = L / N
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    w_old = 0.01 * jnp.exp(-(X**2 + Y**2) / 0.05)
    k_fft = jnp.ones((2 * N, N + 1))
    cfg = PhysicsConfig(
        scheme=IntegrationScheme.PRESCRIBED_KINEMATICS,
        stokes=100.0,
        prescribed_v=-0.5,
    )
    grid_cfg = GridConfig(N=N, L=L)

    def run(h, margin=2.0):
        p, _, _, _, iters, conv = solve_pressure(
            jnp.zeros_like(h),
            w_old,
            h,
            h,
            -0.5,
            k_fft,
            0.01,
            dx,
            cfg.stokes,
            0.0,
            cfg,
            grid_cfg,
            tol=1e-7,
            maxiter=1000,
            count_iterations=True,
            haar_margin=margin,
        )
        assert bool(conv)
        return p, int(iters[0])

    # Deep pocket: wide L/5 disk at h_min = 1e-4 (the benchmark_gmg deep
    # state) gives a sub-2h* patch area ~0.5-0.6, above the default
    # pi*r_contact^2 = 0.32 threshold at every level -- unambiguous Haar
    # regime throughout the hierarchy. Tiny margin forces legacy everywhere,
    # huge margin keeps Haar everywhere.
    a = L / 5.0
    R = jnp.sqrt(X**2 + Y**2)
    pocket = 1e-4 + (1e-3 - 1e-4) * (R / a) ** 2
    bulk = 1e-3 + (1.0 - 1e-3) * (1.0 - jnp.exp(-(((R - a) / (a / 3.0)) ** 2)))
    h_deep = jnp.where(R < a, pocket, bulk)
    assert bool(haar_level_pred(h_deep, dx, 0.01, cfg.stokes, 2.0))
    _, n_haar = run(h_deep, margin=2.0)
    _, n_haar_forced = run(h_deep, margin=1e3)
    _, n_legacy = run(h_deep, margin=1e-6)
    assert n_haar == n_haar_forced  # identical per-level dispatch: all Haar
    assert n_haar != n_legacy

    # Smooth state: default margin stays legacy at every level; a huge
    # margin forces Haar everywhere.
    h_smooth = 0.2 + 0.3 * (X**2 + Y**2)
    _, n_leg_s = run(h_smooth, margin=2.0)
    _, n_leg_s_forced = run(h_smooth, margin=1e-6)
    _, n_haar_s = run(h_smooth, margin=1e3)
    assert n_leg_s == n_leg_s_forced  # identical per-level dispatch: all legacy
    assert n_leg_s != n_haar_s
