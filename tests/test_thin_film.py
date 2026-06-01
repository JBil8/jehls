import os
# Force JAX to use 64-bit precision at the environment level before it loads
os.environ["JAX_ENABLE_X64"] = "True"

import pytest
import jax
import jax.numpy as jnp
from src.physics.lubrication import reynolds_divergence

# Ensure config is locked to 64-bit
jax.config.update("jax_enable_x64", True)

@pytest.mark.parametrize("N", [256, 512, 1024])
def test_reynolds_divergence_analytical(N):
    """
    Verifies the conservative finite-volume Reynolds divergence against an exact analytical solution.
    With float64 enabled, the error will correctly scale down as O(dx^2) for higher N.
    """
    L = 2.0
    dx = L / N
    
    x = jnp.linspace(-L/2, L/2, N, endpoint=False) + dx/2
    X, Y = jnp.meshgrid(x, x, indexing='ij')
    
    h = 1.0 + 0.1 * X
    p = jnp.sin(X) * jnp.sin(Y)
    
    div_num = reynolds_divergence(p, h, dx)
    
    term_x = 0.3 * (1.0 + 0.1 * X)**2 * jnp.cos(X) * jnp.sin(Y) - (1.0 + 0.1 * X)**3 * jnp.sin(X) * jnp.sin(Y)
    term_y = - (1.0 + 0.1 * X)**3 * jnp.sin(X) * jnp.sin(Y)
    div_ana = term_x + term_y
    
    num_interior = div_num[1:-1, 1:-1]
    ana_interior = div_ana[1:-1, 1:-1]
    
    error = float(jnp.max(jnp.abs(num_interior - ana_interior)))
    
    # Tolerance easily handles float64 precision
    tolerance = 2e-4
    assert error < tolerance, f"Grid N={N} failed. Max error {error:.2e} exceeds tolerance {tolerance:.2e}."


@pytest.mark.parametrize("N", [128, 256])
def test_squeeze_film_analytical(N):
    """
    Verifies the spatial operator against the exact squeeze-film pressure profile 
    of a rigid parabola approaching a flat plane.
    """
    L = 4.0
    dx = L / N
    x = jnp.linspace(-L/2, L/2, N, endpoint=False) + dx/2
    X, Y = jnp.meshgrid(x, x, indexing='ij')
    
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
    
    # As mathematically derived, ∇·(h³∇p) for this specific setup evaluates exactly to -12V
    div_ana = -12.0 * V * jnp.ones_like(div_num)
    
    # Check interior cells (avoiding the forced 0.0 Dirichlet padding at the absolute edges)
    num_interior = div_num[1:-1, 1:-1]
    ana_interior = div_ana[1:-1, 1:-1]
    
    error = float(jnp.max(jnp.abs(num_interior - ana_interior)))
    
    # A conservative tolerance since finite difference over a highly nonlinear curve 
    # (1/h^2) naturally carries some O(dx^2) truncation offset
    tolerance = 5e-2
    assert error < tolerance, f"Squeeze film test N={N} failed. Max error {error:.2e}"

if __name__ == "__main__":
    pytest.main(["-v", __file__])