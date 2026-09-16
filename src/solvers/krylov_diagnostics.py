from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.tree_util import tree_leaves, tree_map, tree_reduce


# --- PyTree Math Utilities ---
def _identity(x):
    return x


def _vdot_tree(x, y):
    return tree_reduce(jnp.add, tree_map(jnp.vdot, x, y))


def _vdot_real_tree(x, y):
    return jnp.real(_vdot_tree(x, y))


def _add(x, y):
    return tree_map(jnp.add, x, y)


def _sub(x, y):
    return tree_map(jnp.subtract, x, y)


def _mul(a, x):
    return tree_map(lambda xi: a * xi, x)


# --- Diagnostic CG Solver ---
@partial(jax.jit, static_argnames=["A", "M", "maxiter"])
def cg_diagnostic(A, b, x0=None, *, maxiter=None, tol=1e-5, atol=0.0, M=None):
    """
    A standalone JAX Conjugate Gradient solver that returns diagnostic information.
    Not compatible with reverse-mode autodiff (jax.grad).
    """
    if x0 is None:
        x0 = tree_map(jnp.zeros_like, b)
    if M is None:
        M = _identity
    if maxiter is None:
        size = sum(bi.size for bi in tree_leaves(b))
        maxiter = 10 * size

    # tolerance handling uses the "non-legacy" behavior of scipy.sparse.linalg.cg
    bs = _vdot_real_tree(b, b)
    atol2 = jnp.maximum(jnp.square(tol) * bs, jnp.square(atol))

    def cond_fun(value):
        _, r, gamma, _, k = value
        rs = gamma.real if M is _identity else _vdot_real_tree(r, r)
        return (rs > atol2) & (k < maxiter) & (k >= 0)

    def body_fun(value):
        x, r, gamma, p, k = value

        Ap = A(p)
        alpha = gamma / _vdot_real_tree(p, Ap).astype(dtype)

        x_ = _add(x, _mul(alpha, p))
        r_ = _sub(r, _mul(alpha, Ap))

        z_ = M(r_)
        gamma_ = _vdot_real_tree(r_, z_).astype(dtype)
        beta_ = gamma_ / gamma
        p_ = _add(z_, _mul(beta_, p))

        # Abort cleanly if the residual hits absolute zero to prevent NaNs
        k_ = jnp.where(gamma_ == 0, -10, k + 1)

        return x_, r_, gamma_, p_, k_

    r0 = _sub(b, A(x0))
    p0 = z0 = M(r0)
    dtype = jnp.result_type(*tree_leaves(p0))
    gamma0 = _vdot_real_tree(r0, z0).astype(dtype)

    initial_value = (x0, r0, gamma0, p0, jnp.array(0, dtype=jnp.int32))

    # Execute the solver loop
    final_value = lax.while_loop(cond_fun, body_fun, initial_value)
    x_final, r_final, _, _, k_final = final_value

    # Compute diagnostics
    r_norm = jnp.sqrt(_vdot_real_tree(r_final, r_final))
    b_norm = jnp.sqrt(bs)
    rel_residual = jnp.where(b_norm == 0, r_norm, r_norm / b_norm)

    info = {
        "iterations": k_final,
        "abs_residual": r_norm,
        "rel_residual": rel_residual,
        "converged": (k_final >= 0) & (k_final < maxiter),
    }

    return x_final, info
