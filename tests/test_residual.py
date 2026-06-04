from src.physics.residuals import apply_linear_operator
from src.physics.elasticity import precompute_elastic_kernels
import jax.numpy as jnp
import jax
import pytest
import os
os.environ["JAX_ENABLE_X64"] = "True"


jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("N", [256, 512, 1024])
def test_operator_linearity(N):
    """
    Strictly verifies that the semi-implicit Jacobian operator is perfectly linear 
    with respect to the pressure field. Solver will fail if this is false.
    """
    L = 2.0
    dx = L / N
    dt = 1e-3
    stokes = 1000.0
    E_star = 1.0

    # Grid
    x = jnp.linspace(-L/2, L/2, N, endpoint=False) + dx/2
    X, Y = jnp.meshgrid(x, x, indexing='ij')

    # Setup fixed geometric state
    h_old = 1.0 + 0.1 * X**2 + 0.1 * Y**2
    K_fft = precompute_elastic_kernels(N, dx)

    # Generate two random trial pressure fields
    key = jax.random.PRNGKey(0)
    key1, key2 = jax.random.split(key)
    p1 = jax.random.uniform(key1, shape=(N, N))
    p2 = jax.random.uniform(key2, shape=(N, N))

    # Scalars for linear combination
    alpha = 0.3
    beta = 0.7

    # Evaluate L(a*p1 + b*p2)
    p_combo = alpha * p1 + beta * p2
    L_combo = apply_linear_operator(
        p_combo, h_old, K_fft, dt, dx, stokes, E_star)

    # Evaluate a*L(p1) + b*L(p2)
    L_p1 = apply_linear_operator(p1, h_old, K_fft, dt, dx, stokes, E_star)
    L_p2 = apply_linear_operator(p2, h_old, K_fft, dt, dx, stokes, E_star)
    combo_L = alpha * L_p1 + beta * L_p2

    # Compare
    error = float(jnp.max(jnp.abs(L_combo - combo_L)))

    tolerance = 1e-14 * stokes / (dx**2)

    assert error < tolerance, f"Linearity violated. Max error: {error:.2e}"


if __name__ == "__main__":
    pytest.main(["-v", __file__])
