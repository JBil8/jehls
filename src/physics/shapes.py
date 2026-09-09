import functools

import jax
import jax.numpy as jnp

from config import PatternConfig, PatternType, ShapeConfig, ShapeType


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
        R = jnp.sqrt(X**2 + Y**2)
        R_mod = R * (1.0 + cfg.A_lobs * jnp.cos(cfg.n_lobs * theta))
        return 0.5 * (R_mod**cfg.n)
    elif cfg.shape_type == ShapeType.FLAT:
        return jnp.zeros_like(X)
    else:
        raise ValueError(f"Unknown shape type: {cfg.shape_type}")


@functools.partial(jax.jit, static_argnums=(3,))
def apply_sinusoidal_wave(
    base_shape: jnp.ndarray, X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig
) -> jnp.ndarray:
    if not cfg.add_roughness:
        return base_shape

    roughness = (
        cfg.roughness_amp
        * jnp.sin(2.0 * jnp.pi * 5.0 * X)
        * jnp.sin(2.0 * jnp.pi * 5.0 * Y)
    )
    return base_shape + roughness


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
    dx = X[0, 1] - X[0, 0]

    # Define 2D wavevectors
    q_1d = 2.0 * jnp.pi * jnp.fft.fftfreq(N, d=dx)
    qx, qy = jnp.meshgrid(q_1d, q_1d, indexing="ij")
    q_mag = jnp.sqrt(qx**2 + qy**2)

    # Prevent division by zero at the DC component
    q_mag = jnp.where(q_mag == 0, 1e-10, q_mag)

    # Define Filters to protect the Reynolds Equation
    # q_min limits the macroscopic roll-off
    q_min = 2.0 * jnp.pi / (N * dx / 2.0)

    # q_max is your strict low-pass filter.
    # 8.0 * dx ensures at least 8 grid points per wavelength.
    q_max = 2.0 * jnp.pi / (8.0 * dx)

    # Construct the Power Spectral Density (PSD)
    # H = 0.8 is the Hurst exponent for typical machined/natural surfaces
    H = 0.8
    psd = jnp.where(
        (q_mag >= q_min) & (q_mag <= q_max), q_mag ** (-2.0 * (1.0 + H)), 0.0
    )

    # Generate white noise and color it with the PSD
    white_noise = jax.random.normal(key, shape=(N, N))
    noise_fft = jnp.fft.fft2(white_noise)

    surface_fft = noise_fft * jnp.sqrt(psd)
    roughness = jnp.real(jnp.fft.ifft2(surface_fft))

    # Normalize strictly to the target RMS amplitude
    rms_current = jnp.sqrt(jnp.mean(roughness**2))
    roughness = roughness * (cfg.roughness_amp / (rms_current + 1e-15))

    return base_shape + roughness


@functools.partial(jax.jit, static_argnums=(5,))
def compute_dynamic_shape(
    X: jnp.ndarray,
    Y: jnp.ndarray,
    t: float,
    base_shape: jnp.ndarray,
    beta: float,
    cfg: PatternConfig,
) -> jnp.ndarray:
    if not cfg.pattern_enable:
        return base_shape

    shifted_X = X - 2.0 * beta * t
    start_x = cfg.start_x
    x_local = shifted_X - start_x

    if cfg.pattern_type == PatternType.GAUSSIAN_DEFECT:
        pattern = cfg.pattern_amp * jnp.exp(-(X**2 + Y**2) / (cfg.pattern_width**2))

    elif cfg.pattern_type == PatternType.WAVY_RIDGE:
        k = 2.0 * jnp.pi / cfg.wavelength
        wave = cfg.pattern_amp * 0.5 * (1.0 - jnp.cos(k * x_local + cfg.phase_shift))
        pattern = jnp.where(x_local > 0, wave, 0.0)

    elif cfg.pattern_type == PatternType.CHEVRON:
        k = 2.0 * jnp.pi / cfg.wavelength
        # Add a small regularization parameter to round the tip
        eps = 0.01
        y_smoothed = jnp.sqrt(Y**2 + eps**2)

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
        core_radius = 0.05  # size of flat core region
        envelope = 1.0 - jnp.exp(-(R**2) / (core_radius**2))

        pattern = raw_pattern * envelope

    else:
        pattern = jnp.zeros_like(X)

    return base_shape + pattern
