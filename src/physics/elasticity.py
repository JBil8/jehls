"""FFT-based Boussinesq elasticity and the stiffness kernels it needs.

The elastic deformation of the surface is a convolution with the Love
cell-integral Green's function, evaluated on a ``2N x 2N`` zero-padded grid
via real FFTs. The scalar helpers expose the self-influence (``K_00``), the
edge-neighbour influence (``K_10``) and the Haar detail stiffness used by the
multigrid smoother.

All kernels are dimensionless (Liu et al. 2022). The ``2/pi^2`` prefactor is
applied in :func:`compute_deformation` unless a docstring says otherwise.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import jit, named_scope


def boussinesq_cell_k0(dx: float) -> jax.Array:
    """Central-cell Boussinesq self-response, scaled by ``2/pi^2``.

    Equals ``(2/pi^2) * 4*dx*ln(1 + sqrt(2))``, the cell integral used in
    :func:`precompute_elastic_kernels` before the prefactor is applied.

    Args:
        dx: Grid spacing.

    Returns:
        The self-influence ``K_00`` for one cell.
    """
    return (8.0 * dx / jnp.pi**2) * jnp.log(1.0 + jnp.sqrt(2.0))


def boussinesq_cell_k10(dx: float) -> jax.Array:
    """Edge-neighbour cell integral of the Love kernel (no ``2/pi^2``).

    Uses the same convention as the raw ``4*dx*ln(1+sqrt(2))``
    self-influence. This is the exact corner combination of the Love
    antiderivative ``f(x, y) = x*ln(y+r) + y*ln(x+r)`` over the cell centred
    at ``(dx, 0)``, spanning ``[dx/2, 3dx/2] x [-dx/2, dx/2]``; it equals
    about ``1.03805*dx``.

    Args:
        dx: Grid spacing.

    Returns:
        The edge-neighbour influence ``K_10``.
    """
    a = dx / 2.0

    def f_love(x_val, y_val):
        r = jnp.sqrt(x_val**2 + y_val**2)
        return x_val * jnp.log(y_val + r) + y_val * jnp.log(x_val + r)

    return f_love(3.0 * a, a) - f_love(a, a) - f_love(3.0 * a, -a) + f_love(a, -a)


def boussinesq_detail_k(dx: float) -> jax.Array:
    """Elastic stiffness of the Haar detail subspace, scaled by ``2/pi^2``.

    Equals ``(2/pi^2) * (K00_raw - K10_raw) ~ 0.50406 * dx``. A pressure
    detail whose average over every 2x2 block vanishes has zero net force, so
    its long-range ``1/r`` deflection field cancels (quadrupole, ``1/r^3``):
    the response is genuinely local and the neighbouring cell's deflection
    subtracts from the self-influence. The orthogonal block-mean component is
    long-range and belongs on the coarser multigrid level.

    Args:
        dx: Grid spacing.

    Returns:
        The Haar detail stiffness.
    """
    return boussinesq_cell_k0(dx) - (2.0 / jnp.pi**2) * boussinesq_cell_k10(dx)


def elastic_green_space(N: int, dx: float) -> jnp.ndarray:
    """Real-space Love cell-integral Green's function on the padded grid.

    Evaluated on the ``(2N, 2N)`` zero-padded grid without the ``2/pi^2``
    prefactor (applied downstream in :func:`compute_deformation`). The origin
    is at index ``[0, 0]``; negative offsets wrap to ``[2N - i, 2N - j]``.

    Args:
        N: Side length of the physical grid.
        dx: Grid spacing.

    Returns:
        The Green's function, shape ``(2N, 2N)``.
    """
    n_pad = 2 * N

    # Create wrap-around coordinates for the FFT
    coords = jnp.arange(n_pad)
    x = jnp.where(coords < N, coords * dx, (coords - n_pad) * dx)
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    a = dx / 2.0

    def f_love(x_val, y_val):
        R = jnp.sqrt(x_val**2 + y_val**2)
        return x_val * jnp.log(y_val + R) + y_val * jnp.log(x_val + R)

    # Exact analytical integral over each finite volume cell
    return (
        f_love(X + a, Y + a)
        - f_love(X - a, Y + a)
        - f_love(X + a, Y - a)
        + f_love(X - a, Y - a)
    )


@partial(jit, static_argnums=(0,))
def precompute_elastic_kernels(N: int, dx: float) -> jnp.ndarray:
    """FFT kernel for Boussinesq elasticity on the ``2N x 2N`` padded grid.

    Uses the Love solution for the Green's function, with the central cell
    replaced by the analytical integral over the cell.

    Args:
        N: Side length of the physical grid.
        dx: Grid spacing.

    Returns:
        The real-FFT kernel, shape ``(2N, N + 1)``.
    """
    return jnp.fft.rfft2(elastic_green_space(N, dx))


@named_scope("compute_deformation")
@jit
def compute_deformation(p: jnp.ndarray, k_fft: jnp.ndarray) -> jnp.ndarray:
    """Elastic deformation by zero-padded FFT convolution.

    Args:
        p: Cell-centred pressure, shape ``(N, N)``.
        k_fft: Kernel from :func:`precompute_elastic_kernels`.

    Returns:
        The deformation field, shape ``(N, N)``.
    """
    N = p.shape[0]

    # Zero-pad pressure to 2N x 2N to prevent periodic artifacts
    p_pad = jnp.pad(p, ((0, N), (0, N)), mode="constant")

    # Real FFT forward, multiply, Real IFFT backward
    w_pad = jnp.fft.irfft2(jnp.fft.rfft2(p_pad) * k_fft, s=p_pad.shape)
    w = w_pad[:N, :N] * (2.0 / jnp.pi**2)

    return w
