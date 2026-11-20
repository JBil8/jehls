"""Fractal surface roughness (cross-cutting post-process on the base shape)."""

import functools

import jax
import jax.numpy as jnp

from config import ShapeConfig
from src.constants import HURST


@functools.partial(jax.jit, static_argnums=(3,))
def apply_fractal_roughness(
    base_shape: jnp.ndarray,
    X: jnp.ndarray,
    Y: jnp.ndarray,
    cfg: ShapeConfig,
    key: jax.Array,
) -> jnp.ndarray:

    if not cfg.add_roughness:
        return base_shape

    N = X.shape[0]
    dx = X[1, 0] - X[0, 0]

    # Use standard frequencies for axis 0, and real frequencies for axis 1
    q_1d_0 = 2.0 * jnp.pi * jnp.fft.fftfreq(N, d=dx)
    q_1d_1 = 2.0 * jnp.pi * jnp.fft.rfftfreq(N, d=dx)

    # Meshgrid matches the (N, N//2 + 1) shape of rfft2
    qx, qy = jnp.meshgrid(q_1d_0, q_1d_1, indexing="ij")
    q_mag = jnp.sqrt(qx**2 + qy**2)

    # Prevent division by zero at the DC component
    q_mag = jnp.where(q_mag == 0, 1e-10, q_mag)

    # Define Filters to protect the Reynolds Equation
    q_min = 2.0 * jnp.pi / (N * dx / 2.0)
    q_max = 2.0 * jnp.pi / (8.0 * dx)

    # Construct the Power Spectral Density (PSD)
    psd = jnp.where(
        (q_mag >= q_min) & (q_mag <= q_max), q_mag ** (-2.0 * (1.0 + HURST)), 0.0
    )

    # Generate white noise and take the Real FFT
    white_noise = jax.random.normal(key, shape=(N, N))
    noise_fft = jnp.fft.rfft2(white_noise)

    # Color the noise (psd matches the truncated shape)
    surface_fft = noise_fft * jnp.sqrt(psd)

    # irfft2 automatically returns a strictly real spatial array
    roughness = jnp.fft.irfft2(surface_fft, s=(N, N))

    # Normalize strictly to the target RMS amplitude
    rms_current = jnp.sqrt(jnp.mean(roughness**2))
    roughness = roughness * (cfg.roughness_amp / (rms_current + 1e-15))

    return base_shape + roughness
