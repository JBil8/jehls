import jax
import jax.numpy as jnp
import pytest
from jax.scipy.sparse.linalg import cg as jax_cg

# Adjust the import path to match your project structure
from src.solvers.krylov_diagnostics import cg_diagnostic

jax.config.update("jax_enable_x64", True)


@pytest.fixture
def linear_system():
    """Generates a well-conditioned, diagonally dominant linear system."""
    N = 2000
    key = jax.random.PRNGKey(42)
    key_A, key_x = jax.random.split(key)

    # Generate a  symmetricrandom matrix
    A_mat = jax.random.normal(key_A, (N, N))
    A_mat = (A_mat + A_mat.T) / 2.0

    # Create a strictly positive, highly variable diagonal
    # Using an exponential ensures massive scale differences across the diagonal
    diag_values = jnp.exp(jax.random.normal(key_A, (N,))) * N

    # Make it diagonally dominant and SPD
    A_mat = A_mat + jnp.diag(diag_values)
    x_true = jax.random.normal(key_x, (N,))
    b = A_mat @ x_true

    return A_mat, b, x_true


def test_cg_unconditioned(linear_system):
    A_mat, b, x_true = linear_system

    def A_op(x):
        return A_mat @ x

    tol = 1e-8
    x_solve, info = cg_diagnostic(A_op, b, tol=tol)

    # Verify mathematics
    assert jnp.allclose(x_solve, x_true, atol=1e-6)

    # Verify diagnostics dictionary
    assert info["converged"] == True
    assert info["iterations"] > 0
    assert info["rel_residual"] <= tol


def test_cg_preconditioned(linear_system):
    A_mat, b, x_true = linear_system

    def A_op(x):
        return A_mat @ x

    # Simple Jacobi preconditioner (inverse of the diagonal)
    diag_inv = 1.0 / jnp.diag(A_mat)

    def M_op(x):
        return diag_inv * x

    # Run unconditioned for a baseline
    _, info_base = cg_diagnostic(A_op, b, tol=1e-8)

    # Run preconditioned
    x_solve, info_prec = cg_diagnostic(A_op, b, tol=1e-8, M=M_op)

    assert jnp.allclose(x_solve, x_true, atol=1e-6)
    assert info_prec["converged"] == True

    print(f"Unconditioned iterations: {info_base['iterations']}")
    print(f"Preconditioned iterations: {info_prec['iterations']}")

    # A valid preconditioner should reduce (or equal) the number of iterations
    assert info_prec["iterations"] <= info_base["iterations"]


def test_cg_parity(linear_system):
    A_mat, b, _ = linear_system

    def A_op(x):
        return A_mat @ x

    tol = 1e-8
    maxiter = 150

    # Run native JAX solver
    x_jax, _ = jax_cg(A_op, b, tol=tol, maxiter=maxiter)

    # Run custom diagnostic solver
    x_custom, info = cg_diagnostic(A_op, b, tol=tol, maxiter=maxiter)

    # They should produce the exact same floating-point trajectory
    assert jnp.allclose(x_custom, x_jax, atol=1e-12, rtol=1e-12)
    assert info["converged"]
