import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)


def generate_flat_fractal_roughness(
    key: jax.Array, N: int, L: float, rms_amplitude: float, H: float
) -> jnp.ndarray:
    """Generates a periodic fractal rough surface using a PSD filter."""
    dx = L / N

    # 1. Define wavevectors
    q_1d = 2.0 * jnp.pi * jnp.fft.fftfreq(N, d=dx)
    qx, qy = jnp.meshgrid(q_1d, q_1d, indexing="ij")
    q_mag = jnp.sqrt(qx**2 + qy**2)
    q_mag = jnp.where(q_mag == 0, 1e-10, q_mag)  # Avoid DC singularity

    # 2. Define cutoff frequencies
    q_min = 2.0 * jnp.pi / L
    q_max = 2.0 * jnp.pi / (8.0 * dx)  # Low-pass filter for FV resolution

    # 3. Construct Power Spectral Density
    psd = jnp.where(
        (q_mag >= q_min) & (q_mag <= q_max), q_mag ** (-2.0 * (1.0 + H)), 0.0
    )

    # 4. Generate colored noise
    white_noise = jax.random.normal(key, shape=(N, N))
    noise_fft = jnp.fft.fft2(white_noise)

    surface_fft = noise_fft * jnp.sqrt(psd)
    roughness = jnp.real(jnp.fft.ifft2(surface_fft))

    # 5. Enforce exact RMS amplitude
    rms_current = jnp.sqrt(jnp.mean(roughness**2))
    roughness = roughness * (rms_amplitude / (rms_current + 1e-15))

    return roughness


# --- Execution and Visualization ---
if __name__ == "__main__":
    # Parameters
    N = 512  # Kept small for fast 3D plotting; increase to test higher resolutions
    L = 4.0
    rms_amplitude = 0.05
    H = 0.8  # Hurst exponent
    seed = 42

    # Coordinate grid
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False)
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    # Generate
    key = jax.random.PRNGKey(seed)
    Z = generate_flat_fractal_roughness(key, N, L, rms_amplitude, H)

    # Plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Use strides to downsample the plot mesh if N is very large
    surf = ax.plot_surface(
        X, Y, Z, cmap="terrain", antialiased=True, rstride=1, cstride=1
    )

    ax.set_title(f"Fractal Roughness (H={H}, RMS={rms_amplitude})")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z (Height)")

    # Equalize aspect ratio for visual accuracy
    ax.set_box_aspect((1, 1, 0.2))
    plt.colorbar(surf, shrink=0.5, aspect=10)
    plt.tight_layout()
    plt.show()
