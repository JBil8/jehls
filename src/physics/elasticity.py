import jax.numpy as jnp
from jax import jit, named_scope


def boussinesq_cell_k0(dx: float) -> float:
    """Central-cell Boussinesq self-response scaled by the 2/pi^2 prefactor.

    Equals (2/pi^2) * 4*dx*ln(1+sqrt(2)) -- the cell integral used in
    precompute_elastic_kernels before the prefactor is applied.
    """
    return (8.0 * dx / jnp.pi**2) * jnp.log(1.0 + jnp.sqrt(2.0))


def precompute_elastic_kernels(N: int, dx: float) -> jnp.ndarray:
    """
    Computes the 2D FFT kernel for Boussinesq elasticity on a 2N x 2N padded grid.
    """
    n_pad = 2 * N

    # Create wrap-around coordinates for the FFT
    coords = jnp.arange(n_pad)
    x = jnp.where(coords < N, coords * dx, (coords - n_pad) * dx)
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    R = jnp.sqrt(X**2 + Y**2)

    # Analytical integration of 1/r over the central square cell [-dx/2, dx/2]^2
    origin_val = 4.0 * dx * jnp.log(1.0 + jnp.sqrt(2.0))

    # Evaluate 1/r everywhere else
    k_spatial = jnp.where(R == 0, origin_val, dx**2 / R)

    # Store the FFT
    return jnp.fft.fft2(k_spatial)


@named_scope("compute_deformation")
@jit
def compute_deformation(p: jnp.ndarray, k_fft: jnp.ndarray) -> jnp.ndarray:
    """
    Computes elastic deformation via zero-padded convolution.
    """
    N = p.shape[0]

    # Zero-pad pressure to 2N x 2N to prevent periodic artifacts
    p_pad = jnp.pad(p, ((0, N), (0, N)), mode="constant")

    # Convolution theorem
    w_pad = jnp.fft.ifft2(jnp.fft.fft2(p_pad) * k_fft)

    # Extract the physical N x N domain
    w = jnp.real(w_pad[:N, :N]) * (2.0 / jnp.pi**2)

    return w
