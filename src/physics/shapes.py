import functools

import jax
import jax.numpy as jnp

from config import PatternConfig, PatternType, ShapeConfig, ShapeType
from src.constants import CHEVRON_TIP_EPS, HURST, SPIRAL_CORE_RADIUS


@functools.partial(jax.jit, static_argnums=(2,))
def generate_base_shape(
    X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig
) -> jnp.ndarray:
    if cfg.shape_type == ShapeType.AXISYMMETRIC:
        R = jnp.sqrt(X**2 + Y**2)
        return 0.5 * (R**cfg.n)
    elif cfg.shape_type == ShapeType.ELLIPSOID:
        R = jnp.sqrt((X / cfg.aspect_ratio) ** 2 + Y**2)
        return 0.5 * (R**cfg.n)
    elif cfg.shape_type == ShapeType.LOBE:
        theta = jnp.arctan2(Y, X)
        R = jnp.sqrt((X / cfg.aspect_ratio) ** 2 + Y**2)
        r_mod = R * (1.0 + cfg.A_lobs * jnp.cos(cfg.n_lobs * theta))
        return 0.5 * (r_mod**cfg.n)
    elif cfg.shape_type == ShapeType.FLAT:
        return jnp.zeros_like(X)
    else:
        raise ValueError(f"Unknown shape type: {cfg.shape_type}")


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


@functools.partial(jax.jit, static_argnums=(4,))
def compute_dynamic_shape(
    X: jnp.ndarray,
    Y: jnp.ndarray,
    base_shape: jnp.ndarray,
    x_shift: float,
    cfg: PatternConfig,
) -> jnp.ndarray:
    if not cfg.pattern_enable:
        return base_shape

    shifted_X = X - x_shift
    start_x = cfg.start_x
    x_local = shifted_X - start_x

    if cfg.pattern_type == PatternType.GAUSSIAN_DEFECT:
        pattern = cfg.pattern_amp * jnp.exp(-(X**2 + Y**2) / (cfg.pattern_width**2))

    elif cfg.pattern_type == PatternType.WAVY_RIDGE:
        k = 2.0 * jnp.pi / cfg.wavelength
        wave = cfg.pattern_amp * (1.0 - jnp.cos(k * x_local + cfg.phase_shift))
        pattern = jnp.where(x_local > 0, wave, 0.0)

    elif cfg.pattern_type == PatternType.CHEVRON:
        k = 2.0 * jnp.pi / cfg.wavelength
        y_smoothed = jnp.sqrt(Y**2 + CHEVRON_TIP_EPS**2)

        arg = (
            k * (x_local * jnp.cos(cfg.angle) + y_smoothed * jnp.sin(cfg.angle))
            + cfg.phase_shift
        )
        pattern = cfg.pattern_amp * (1.0 - jnp.cos(arg))
    elif cfg.pattern_type == PatternType.RING_DEFECT:
        R = jnp.sqrt(x_local**2 + Y**2)
        pattern = cfg.pattern_amp * jnp.exp(
            -((R - cfg.ring_radius) ** 2) / (cfg.pattern_width**2)
        )
    elif cfg.pattern_type == PatternType.SPIRAL:
        R = jnp.sqrt(x_local**2 + Y**2)
        theta = jnp.arctan2(Y, x_local)
        k = 2.0 * jnp.pi / cfg.wavelength
        arg = k * R - cfg.n_spiral * theta + cfg.phase_shift
        raw_pattern = cfg.pattern_amp * 0.5 * (1.0 - jnp.cos(arg))

        # Force the amplitude to smoothly decay to zero at the origin
        envelope = 1.0 - jnp.exp(-(R**2) / (SPIRAL_CORE_RADIUS**2))

        pattern = raw_pattern * envelope

    else:
        pattern = jnp.zeros_like(X)

    return base_shape + pattern
