import os

# Force JAX to use 64-bit precision at the environment level before it loads
os.environ["JAX_ENABLE_X64"] = "True"

import jax
import jax.numpy as jnp
import pytest

from src.physics.lubrication import (
    compute_couette_term,
    compute_tangential_forces,
    reynolds_divergence,
)

# Ensure config is locked to 64-bit
jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("N", [256, 512, 1024])
def test_reynolds_divergence_analytical(N):
    """
    Verifies the conservative finite-volume Reynolds divergence against an exact analytical solution.
    """
    L = 2.0
    dx = L / N

    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    h = 1.0 + 0.1 * X
    p = jnp.sin(X) * jnp.sin(Y)

    div_num = reynolds_divergence(p, h, dx)

    term_x = 0.3 * (1.0 + 0.1 * X) ** 2 * jnp.cos(X) * jnp.sin(Y) - (
        1.0 + 0.1 * X
    ) ** 3 * jnp.sin(X) * jnp.sin(Y)
    term_y = -((1.0 + 0.1 * X) ** 3) * jnp.sin(X) * jnp.sin(Y)
    div_ana = term_x + term_y

    num_interior = div_num[1:-1, 1:-1]
    ana_interior = div_ana[1:-1, 1:-1]

    error = float(jnp.max(jnp.abs(num_interior - ana_interior)))

    # Tolerance easily handles float64 precision
    tolerance = 2e-4
    assert error < tolerance, (
        f"Grid N={N} failed. Max error {error:.2e} exceeds tolerance {tolerance:.2e}."
    )


@pytest.mark.parametrize("N", [128, 256])
def test_squeeze_film_analytical(N):
    """
    Verifies the spatial operator against the exact squeeze-film pressure profile
    of a rigid parabola approaching a flat plane.
    """
    L = 4.0
    dx = L / N
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    # Physics parameters
    R = 1.0
    V = 1.0
    h0 = 0.5

    # Analytical fields
    h = h0 + (X**2 + Y**2) / (2.0 * R)
    # Setting eta=1 for the standalone spatial operator test
    p = (3.0 * R * V) / (h**2)

    # Compute numerical divergence
    div_num = reynolds_divergence(p, h, dx)

    # ∇·(h³∇p) for this setup evaluates exactly to -12V
    div_ana = -12.0 * V * jnp.ones_like(div_num)

    # Avoiding the forced 0.0 Dirichlet padding at the absolute edges
    num_interior = div_num[1:-1, 1:-1]
    ana_interior = div_ana[1:-1, 1:-1]

    error = float(jnp.max(jnp.abs(num_interior - ana_interior)))

    tolerance = 5e-2
    assert error < tolerance, f"Squeeze film test N={N} failed. Max error {error:.2e}"


def test_couette_term_linear_wedge():
    # Setup Grid
    N = 100
    L = 2.0
    dx = L / N
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    # Create linear wedge: h(x,y) = 3.0 * X + 1.0
    slope = 3.0
    h = slope * X + 1.0
    beta = 2.0

    # Execute Couette computation
    couette = compute_couette_term(h, dx, beta)

    # Analytical Expectation: (beta / 2) * dh/dx = (2.0 / 2.0) * 3.0 = 3.0
    expected_value = (beta / 2.0) * slope

    # Assert interior nodes match perfectly
    # (Excluding boundaries where 1st-order diff is used, though for linear it is also exact)
    assert jnp.allclose(couette[1:-1, 1:-1], expected_value, rtol=1e-6), (
        f"Couette term test failed. Expected {expected_value}, got {couette[1:-1, 1:-1]}"
    )


def test_tangential_force_computation():

    N = 8192
    dx = 0.1
    L_y = N * dx

    # 1D arrays broadcasted to 2D
    x = jnp.arange(N) * dx
    X, _ = jnp.meshgrid(x, x, indexing="ij")

    # Manufactured fields
    h_field = 2.0 + X
    p_field = X**2
    beta = 1.5
    stokes = 1000.0

    # Calculate JAX output
    F_x_computed, F_y_computed = compute_tangential_forces(
        p_field, h_field, dx, stokes, beta
    )

    # --- Analytical Verification ---
    x_max = N * dx

    # Shape Drag: Integral of (x^2 * 1.0) dx
    form_expected = ((x_max**3) / 3.0) * L_y

    # Couette Shear: Integral of (beta / (2 + x)) dx
    # int beta/(2+x) dx = beta * ln(2+x)
    couette_expected = (beta * (jnp.log(2.0 + x_max) - jnp.log(2.0))) * L_y

    # Poiseuille Shear: Integral of 0.5 * (2 + x) * (2x) dx = Integral (2x + x^2) dx
    # int (2x + x^2) dx = x^2 + x^3 / 3
    poiseuille_expected = ((x_max**2) + (x_max**3) / 3.0) * L_y

    F_x_expected = form_expected + couette_expected + poiseuille_expected

    # Tolerance must accommodate numerical integration error (Riemann sum vs analytical integral)
    tolerance = 1e-3
    assert jnp.isclose(F_x_computed, F_x_expected, rtol=tolerance), (
        f"Tangential force test failed. Expected {F_x_expected:.4f}, got {F_x_computed:.4f}"
    )


if __name__ == "__main__":
    pytest.main(["-v", __file__])
