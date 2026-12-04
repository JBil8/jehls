"""Consistency guards for the solver bootstrap and the duplicated hot stencils.

The production hot paths deliberately duplicate the face-conductivity and
divergence stencil (smoother, matvec, dense coarse matrix) to keep the GPU
elementwise chain fused into one kernel. These tests assert the copies stay
algebraically identical: that is what makes the multigrid correction represent
the same operator CG is solving, and what keeps the exact coarse solve
consistent with the matrix-free matvec.
"""

import jax
import jax.numpy as jnp
from numpy import testing as npt

from config import GridConfig
from src.physics.elasticity import precompute_elastic_kernels
from src.physics.lubrication import reynolds_divergence_from_h
from src.solvers.linear import (
    build_coarsest_preconditioner,
    build_dense_elastic_matrix,
    build_dense_fluid_matrix,
    compute_fluid_diagonal_from_h,
    get_multigrid_levels,
    jacobi_smooth,
)

jax.config.update("jax_enable_x64", True)


def _random_gap(key, n=8):
    """Well-conditioned positive gap with strong cell-to-cell variation."""
    return 0.5 + 0.5 * jax.random.uniform(key, (n, n), minval=0.0, maxval=1.0)


def test_build_coarsest_preconditioner_matches_manual_construction():
    """The shared bootstrap stays bit-identical to the documented recipe."""
    grid_cfg = GridConfig(N=64, L=2.0)
    levels = get_multigrid_levels(grid_cfg)
    stride = 2 ** (levels - 1)
    n_coarsest = grid_cfg.N // stride
    k_fft = precompute_elastic_kernels(n_coarsest, grid_cfg.dx * stride)
    expected = build_dense_elastic_matrix(k_fft, n_coarsest)

    npt.assert_array_equal(build_coarsest_preconditioner(grid_cfg), expected)


def test_dense_fluid_matrix_matches_fused_divergence():
    """The coarse fluid operator equals the fused Reynolds divergence."""
    n, dx, dt, stokes = 8, 0.1, 0.5, 3.0
    h = _random_gap(jax.random.PRNGKey(0), n)
    p = jax.random.normal(jax.random.PRNGKey(1), (n, n))

    dense = build_dense_fluid_matrix(h**3, dx, dt, stokes)
    expected = -dt * stokes * reynolds_divergence_from_h(p, h, dx)

    npt.assert_allclose(dense @ p.ravel(), expected.ravel(), rtol=1e-12, atol=1e-14)


def test_smoother_divergence_matches_reynolds_operator():
    """The smoother's fused divergence equals ``reynolds_divergence_from_h``.

    With ``K_00 = 0``, ``r = 0`` and a single unit weight, one smoother sweep is
    ``e + D^-1 * dt * stokes * div(h^3 grad e)``, so the divergence is
    recoverable exactly from the update and the fluid diagonal.
    """
    n, dx, dt, stokes = 8, 0.1, 1.0, 1.0
    h = _random_gap(jax.random.PRNGKey(2), n)
    field = jax.random.normal(jax.random.PRNGKey(3), (n, n))

    smoothed = jacobi_smooth(
        field,
        jnp.zeros_like(field),
        h,
        dt,
        dx,
        stokes,
        K_00=0.0,
        omegas=jnp.array([1.0]),
    )
    diag = compute_fluid_diagonal_from_h(h, dt, dx, stokes)
    recovered = (smoothed - field) * diag / (dt * stokes)

    npt.assert_allclose(
        recovered, reynolds_divergence_from_h(field, h, dx), rtol=1e-12, atol=1e-13
    )
