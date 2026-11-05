from functools import partial

import jax.numpy as jnp
from jax import jit, named_scope


def boussinesq_cell_k0(dx: float) -> float:
    """Central-cell Boussinesq self-response scaled by the 2/pi^2 prefactor.

    Equals (2/pi^2) * 4*dx*ln(1+sqrt(2)) -- the cell integral used in
    precompute_elastic_kernels before the prefactor is applied.
    """
    return (8.0 * dx / jnp.pi**2) * jnp.log(1.0 + jnp.sqrt(2.0))


def elastic_green_space(N: int, dx: float) -> jnp.ndarray:
    """Real-space Love cell-integral Green's function on the (2N, 2N) padded
    grid, WITHOUT the 2/pi^2 prefactor (applied downstream in
    compute_deformation). Origin at index [0, 0]; negative offsets wrap to
    [2N - i, 2N - j]."""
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
    """
    Computes the 2D FFT kernel for Boussinesq elasticity on a 2N x 2N padded grid.
    Uses the love solution for the Green's function, with the central cell value
    replaced by the analytical integral over the cell.
    """
    return jnp.fft.rfft2(elastic_green_space(N, dx))


@named_scope("compute_deformation")
@jit
def compute_deformation(p: jnp.ndarray, k_fft: jnp.ndarray) -> jnp.ndarray:
    """
    Computes elastic deformation via zero-padded convolution.
    """
    N = p.shape[0]

    # Zero-pad pressure to 2N x 2N to prevent periodic artifacts
    p_pad = jnp.pad(p, ((0, N), (0, N)), mode="constant")

    # Real FFT forward, multiply, Real IFFT backward
    w_pad = jnp.fft.irfft2(jnp.fft.rfft2(p_pad) * k_fft, s=p_pad.shape)
    w = w_pad[:N, :N] * (2.0 / jnp.pi**2)

    return w
