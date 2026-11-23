"""build_dense_elastic_matrix: the chunked identity probing (DENSE_PROBE_BATCH
columns per lax.map pass) must reproduce the full-vmap-over-identity
construction — per-column arithmetic is identical, so any difference is
batched-FFT round-off — and must match the matrix-free operator."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.physics.elasticity import compute_deformation, precompute_elastic_kernels
from src.solvers.linear import build_dense_elastic_matrix


def _reference_dense_elastic_matrix(k_fft, n):
    """Full vmap over the identity (the pre-chunking construction)."""

    def apply_elastic_flat(p_flat):
        return compute_deformation(p_flat.reshape((n, n)), k_fft).flatten()

    return jax.vmap(apply_elastic_flat)(jnp.eye(n * n)).T


@pytest.mark.parametrize("n_coarsest", [8, 32, 64])
def test_chunked_matches_full_vmap(n_coarsest):
    dx = 0.1
    k_fft = precompute_elastic_kernels(n_coarsest, dx)
    built = build_dense_elastic_matrix(k_fft, n_coarsest)
    reference = _reference_dense_elastic_matrix(k_fft, n_coarsest)
    assert built.shape == (n_coarsest**2, n_coarsest**2)
    # n=8, 32 stay in the small-grid vmap branch (n_sq <= DENSE_PROBE_BATCH);
    # n=64 (n_sq=4096) exercises the lax.map path with 4 batches.
    np.testing.assert_allclose(built, reference, rtol=1e-10, atol=1e-12)


def test_built_matrix_matches_matrix_free_operator():
    n = 32
    dx = 0.1
    key = jax.random.PRNGKey(0)
    p = jax.random.normal(key, (n, n), dtype=jnp.float64)
    k_fft = precompute_elastic_kernels(n, dx)
    built = build_dense_elastic_matrix(k_fft, n)
    w_dense = (built @ p.flatten()).reshape(n, n)
    w_free = compute_deformation(p, k_fft)
    np.testing.assert_allclose(w_dense, w_free, rtol=1e-10, atol=1e-12)
