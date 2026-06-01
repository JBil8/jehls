import pytest
import jax.numpy as jnp
from src.physics.elasticity import precompute_elastic_kernels, compute_deformation

# Parameterize the test to run automatically across three different grid sizes
@pytest.mark.parametrize("N", [256, 512, 1024])
def test_hertzian_contact_accuracy(N):
    """
    Verifies the FFT-based Boussinesq convolution against 3D Hertzian contact theory.
    """
    L = 2.0
    dx = L / N
    
    # Physics parameters
    E_star = 1.0
    R = 1.0
    F = 0.1
    
    # Hertz theory formulas
    a = (3.0 * F * R / (4.0 * E_star))**(1.0 / 3.0)
    p0 = 3.0 * F / (2.0 * jnp.pi * a**2)
    d = a**2 / R
    
    # Grid construction
    x = jnp.linspace(-L/2, L/2, N, endpoint=False) + dx/2
    X, Y = jnp.meshgrid(x, x, indexing='ij')
    R_grid = jnp.sqrt(X**2 + Y**2)
    
    # Analytical pressure profile (Hertzian hemisphere)
    p = jnp.where(R_grid <= a, p0 * jnp.sqrt(1.0 - (R_grid/a)**2), 0.0)
    
    # Compute deformation numerically
    K_fft = precompute_elastic_kernels(N, dx)
    w_num = compute_deformation(p, K_fft, E_star)
    
    # Analytical deformation inside contact area
    w_ana = d - R_grid**2 / (2.0 * R)
    
    # Calculate error inside the contact area (staying 10% away from the singular edge)
    mask = R_grid <= (0.9 * a) 
    error = float(jnp.max(jnp.abs(w_num[mask] - w_ana[mask])))
    
    # Stricter tolerance for finer grids
    tolerance = 2e-4
    
    assert error < tolerance, f"Grid N={N} failed. Max error {error:.2e} exceeds tolerance {tolerance:.2e}."