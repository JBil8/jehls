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


# --- Diagnostic BiCGSTAB Solver ---
@partial(jax.jit, static_argnames=["A", "M", "maxiter"])
def bicgstab_diag(A, b, x0=None, *, tol=1e-5, atol=0.0, maxiter=None, M=None):
    """
    A standalone JAX BiCGSTAB solver that returns diagnostic information.
    Not compatible with reverse-mode autodiff (jax.grad).
    """
    if x0 is None:
        x0 = tree_map(jnp.zeros_like, b)
    if M is None:
        M = _identity
    if maxiter is None:
        size = sum(bi.size for bi in tree_leaves(b))
        maxiter = 10 * size

    bs = _vdot_real_tree(b, b)
    atol2 = jnp.maximum(jnp.square(tol) * bs, jnp.square(atol))

    def cond_fun(value):
        x, r, *_, k = value
        rs = _vdot_real_tree(r, r)
        # Check breakdown or convergence
        return (rs > atol2) & (k < maxiter) & (k >= 0)

    def body_fun(value):
        x, r, rhat, alpha, omega, rho, p, q, k = value
        rho_ = _vdot_tree(rhat, r)
        beta = (rho_ / rho) * (alpha / omega)

        p_ = _add(r, _mul(beta, _sub(p, _mul(omega, q))))
        phat = M(p_)
        q_ = A(phat)

        alpha_ = rho_ / _vdot_tree(rhat, q_)
        s = _sub(r, _mul(alpha_, q_))

        exit_early = _vdot_real_tree(s, s) < atol2

        shat = M(s)
        t = A(shat)
        omega_ = _vdot_tree(t, s) / _vdot_tree(t, t)

        x_ = tree_map(
            partial(jnp.where, exit_early),
            _add(x, _mul(alpha_, phat)),
            _add(x, _add(_mul(alpha_, phat), _mul(omega_, shat))),
        )
        r_ = tree_map(partial(jnp.where, exit_early), s, _sub(s, _mul(omega_, t)))

        k_ = jnp.where((omega_ == 0) | (alpha_ == 0), -11, k + 1)
        k_ = jnp.where((rho_ == 0), -10, k_)
        return x_, r_, rhat, alpha_, omega_, rho_, p_, q_, k_

    r0 = _sub(b, A(x0))
    # Extract dtype dynamically from the input PyTree
    dtype = tree_leaves(b)[0].dtype
    rho0 = alpha0 = omega0 = jnp.array(1.0, dtype=dtype)

    initial_value = (
        x0,
        r0,
        r0,
        alpha0,
        omega0,
        rho0,
        r0,
        r0,
        jnp.array(0, dtype=jnp.int32),
    )

    # Execute the solver loop
    final_value = lax.while_loop(cond_fun, body_fun, initial_value)
    x_final, r_final, _, _, _, _, _, _, k_final = final_value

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
