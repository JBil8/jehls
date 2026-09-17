import jax.numpy as jnp
import jax.scipy.special as jsp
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
    k_fft = precompute_elastic_kernels(N, dx)
    w_num = compute_deformation(p, k_fft)

    # Central deformation is 1.0, and the parabolic curvature is 0.5 * r^2.
    w_ana = 1.0 - 0.5 * R_grid**2

    # Calculate error inside the contact area (staying 10% away from the singular edge)
    mask = R_grid <= 0.9
    error = float(jnp.max(jnp.abs(w_num[mask] - w_ana[mask])))

    tolerance = 1e-5

    assert error < tolerance, (
        f"Grid N={N} failed. Max error {error:.2e} exceeds tolerance {tolerance:.2e}."
    )


@pytest.mark.parametrize("N", [512, 1024, 2048])
def test_boussinesq_convergence_error(N):
    """
    Verifies O(dx^2) convergence of the FFT-based elastic solver using an
    infinitely differentiable Gaussian pressure profile to avoid boundary singularities.
    """
    L = 4.0
    dx = L / N
    a = 0.3  # Decay length scale. Small enough to prevent periodic boundary aliasing.

    # Grid construction
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    R_grid = jnp.sqrt(X**2 + Y**2)

    # Smooth Gaussian pressure
    p = jnp.exp(-((R_grid / a) ** 2))

    # Analytical solution for the convolution of a Gaussian with 1/r,
    # scaled by your hardcoded 2/pi^2 prefactor.
    # w_ana = (2/pi^2) * a * pi^(3/2) * I0(r^2 / 2a^2) * exp(-r^2 / 2a^2)
    w_ana = (2.0 * a / jnp.sqrt(jnp.pi)) * jsp.i0e(R_grid**2 / (2.0 * a**2))

    # Compute numerically
    k_fft = precompute_elastic_kernels(N, dx)
    w_num = compute_deformation(p, k_fft)

    # Calculate maximum absolute error over the entire domain
    error = float(jnp.max(jnp.abs(w_num - w_ana)))

    # For an exact O(dx^2) Love scheme on this Gaussian, the empirical error
    # strictly follows C * dx^2. We set the bound slightly above the theoretical line.
    expected_error_bound = 0.5 * dx**2

    assert error < expected_error_bound, (
        f"Grid N={N} failed. Max error {error:.2e} exceeds "
        f"O(dx^2) bound {expected_error_bound:.2e}."
    )
