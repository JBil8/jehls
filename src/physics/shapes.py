import jax.numpy as jnp
import jax
import functools
from config import PatternConfig, PatternType, ShapeConfig, ShapeType

@functools.partial(jax.jit, static_argnums=(2,))
def generate_base_shape(X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig) -> jnp.ndarray:
    """
    Generates the macroscopic base shape of the slider/indenter.
    """
    if cfg.type == ShapeType.AXISYMMETRIC:
        R = jnp.sqrt(X**2 + Y**2)
        return cfg.c * (R ** cfg.n)
        
    elif cfg.type == ShapeType.ELLIPSOID:
        R_eff = jnp.sqrt(X**2 + (Y * cfg.aspect_ratio)**2)
        return cfg.c * (R_eff ** cfg.n)
    
    elif cfg.type == ShapeType.LOBE:
        R = jnp.sqrt(X**2 + Y**2)
        theta = jnp.arctan2(Y, X)
        lobe_pattern = 1.0 + cfg.A_lobs * jnp.cos(cfg.n_lobs * theta)
        return cfg.c * (R ** cfg.n) * lobe_pattern

    else:
        raise ValueError(f"Unknown shape type: {cfg.type}")


@functools.partial(jax.jit, static_argnums=(3,))
def apply_roughness(base_shape: jnp.ndarray, X: jnp.ndarray, Y: jnp.ndarray, cfg: ShapeConfig) -> jnp.ndarray:
    """
    Applies a static high-frequency cross-hatch roughness to the base shape if enabled.
    """
    if not cfg.add_roughness:
        return base_shape
        
    roughness = cfg.roughness_amp * jnp.sin(2.0 * jnp.pi * cfg.rough_freq * X) * \
                                    jnp.sin(2.0 * jnp.pi * cfg.rough_freq * Y)
    return base_shape + roughness


@functools.partial(jax.jit, static_argnums=(5,))
def compute_dynamic_shape(X: jnp.ndarray, Y: jnp.ndarray, t: float, 
                          base_shape: jnp.ndarray, beta: float, 
                          cfg: PatternConfig) -> jnp.ndarray:
    """
    Computes moving topography using a Galilean shift. 
    Masks the pattern spatially to allow a smooth initialization zone.
    """
    if not cfg.enable:
        return base_shape

    # Advect the coordinate system with the substrate
    shifted_X = X - beta * t
    
    # Local coordinate relative to where the pattern starts
    x_local = shifted_X - cfg.start_x

    if cfg.type == PatternType.SINGLE_DIMPLE:
        pattern = -cfg.amplitude * jnp.exp(-(x_local**2 + Y**2) / (cfg.width**2))
        
    elif cfg.type == PatternType.SINGLE_BUMP:
        pattern = cfg.amplitude * jnp.exp(-(x_local**2 + Y**2) / (cfg.width**2))
        
    elif cfg.type == PatternType.WAVY_RIDGE:
        # C1 continuous transition: 1 - cos(x) ensures slope is 0 at x_local = 0.
        k = 2.0 * jnp.pi / cfg.wavelength
        wave = cfg.amplitude * 0.5 * (1.0 - jnp.cos(k * x_local))
        
        # Mask: strictly zero before the start coordinate
        pattern = jnp.where(x_local > 0, wave, 0.0)
        
    else:
        pattern = jnp.zeros_like(X)

    return base_shape + pattern