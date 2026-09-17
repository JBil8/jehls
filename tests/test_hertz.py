import jax.numpy as jnp
import pytest

from src.physics.elasticity import compute_deformation, precompute_elastic_kernels


# N=4096 performs float64 FFTs on 8192x8192 padded grids — too heavy for every test run
@pytest.mark.parametrize("N", [2048, pytest.param(4096, marks=pytest.mark.slow)])
def test_hertzian_contact_accuracy(N):
    """
    Verifies the FFT-based Boussinesq convolution against the universal
    dimensionless Hertzian contact theory.
    """
    L = 4.0
    dx = L / N

    # Grid construction
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    R_grid = jnp.sqrt(X**2 + Y**2)

    # Universal dimensionless Hertzian pressure profile (a = 1.0, p_max = 1.0)
    p = jnp.where(R_grid <= 1.0, jnp.sqrt(jnp.maximum(1.0 - R_grid**2, 0.0)), 0.0)

    # Compute deformation numerically using the hardcoded 2/pi^2 prefactor
    K_fft = precompute_elastic_kernels(N, dx)
    w_num = compute_deformation(p, K_fft)

    # Central deformation is 1.0, and the parabolic curvature is 0.5 * r^2.
    w_ana = 1.0 - 0.5 * R_grid**2

    # Calculate error inside the contact area (staying 10% away from the singular edge)
    mask = R_grid <= 0.9
    error = float(jnp.max(jnp.abs(w_num[mask] - w_ana[mask])))

    tolerance = 2e-4

    assert error < tolerance, (
        f"Grid N={N} failed. Max error {error:.2e} exceeds tolerance {tolerance:.2e}."
    )
