import jax
import jax.numpy as jnp
from typing import Dict, Optional

def _integrate_boussinesq_singularity(dx, dy):
    """
    Computes the analytical integral of 1/r over a central rectangular pixel 
    [-dx/2, dx/2] x [-dy/2, dy/2].
    """
    a = dx / 2.0
    b = dy / 2.0
    
    term1 = a * jnp.log((b + jnp.sqrt(a**2 + b**2)) / a)
    term2 = b * jnp.log((a + jnp.sqrt(a**2 + b**2)) / b)
    
    return 4.0 * (term1 + term2)

def precompute_elastic_kernels(grid_cfg) -> Dict[str, jnp.ndarray]:
    """
    Computes the frequency-domain kernels for DC-FFT.
    """
    N = grid_cfg.N
    dx = grid_cfg.dx
    
    # 1. Coordinate Grid for Kernel (2N x 2N)
    k_coords = jnp.roll(jnp.arange(-N, N), -N) * dx 
    X, Y = jnp.meshgrid(k_coords, k_coords)
    R = jnp.sqrt(X**2 + Y**2)
    
    # --- A. Normal Kernel (Pressure -> Normal Disp) ---
    # Geometric form: 1/r. Division by zero produces 'inf', which we mask out.
    K_zz = jnp.where(R == 0, 0.0, 1.0 / R)
    
    # Singularity Correction at (0,0)
    integral_val = _integrate_boussinesq_singularity(dx, dx)
    K_zz = K_zz.at[0, 0].set(integral_val / (dx * dx))
    
    # --- B. Tangential Kernels (Shear -> Normal Disp) ---
    # Geometric form: x / r^2
    R2 = R**2
    # We use safe division logic: if R=0, return 0.0, else return X/R^2
    K_zx = jnp.where(R == 0, 0.0, X / R2)
    K_zy = jnp.where(R == 0, 0.0, Y / R2)
        
    # FFT Transforms (Real FFT)
    return {
        "K_zz": jnp.fft.rfft2(K_zz),
        "K_zx": jnp.fft.rfft2(K_zx),
        "K_zy": jnp.fft.rfft2(K_zy)
    }

def compute_deformation(
    p_bar: jnp.ndarray, 
    shear_x_bar: Optional[jnp.ndarray], 
    shear_y_bar: Optional[jnp.ndarray], 
    kernels: Dict[str, jnp.ndarray], 
    phys_cfg,
    grid_cfg
) -> jnp.ndarray:
    """
    Computes dimensionless deformation w_bar.
    Coefficient = 2 / pi^2 based on Liu et al. (2022).
    """
    N = grid_cfg.N
    
    # 1. Pad Input (0 to N) -> (2N x 2N)
    p_pad = jnp.pad(p_bar, ((0, N), (0, N)))
    
    # 2. FFT
    p_hat = jnp.fft.rfft2(p_pad)
    
    # 3. Convolution (Spectral Domain)
    w_hat = kernels["K_zz"] * p_hat
    
    # 4. Tangential Contributions
    if (shear_x_bar is not None) and (shear_y_bar is not None):
        nu = phys_cfg.nu
        # Ratio C_cerruti / C_bouss = (1-2v) / (1-v) * 0.5 factor adjustment?
        # Actually, let's keep it simple: relative scaling factor
        cerruti_factor = (1.0 - 2.0 * nu) / (2.0 * (1.0 - nu))
        
        sx_pad = jnp.pad(shear_x_bar, ((0, N), (0, N)))
        sy_pad = jnp.pad(shear_y_bar, ((0, N), (0, N)))
        
        w_hat += cerruti_factor * (kernels["K_zx"] * jnp.fft.rfft2(sx_pad))
        w_hat += cerruti_factor * (kernels["K_zy"] * jnp.fft.rfft2(sy_pad))

    # 5. Inverse FFT & Crop
    w_pad = jnp.fft.irfft2(w_hat, s=p_pad.shape)
    w_bar = w_pad[:N, :N]
    
    # 6. Apply Dimensionless Coefficient
    area_factor = grid_cfg.dx * grid_cfg.dx
    coeff = (2.0 / (jnp.pi**2)) * area_factor
    
    return w_bar * coeff

def compute_elastic_residual(
    w_bar: jnp.ndarray,
    p_bar: jnp.ndarray,
    shear_x_bar: Optional[jnp.ndarray],
    shear_y_bar: Optional[jnp.ndarray],
    kernels: Dict[str, jnp.ndarray],
    phys_cfg,
    grid_cfg
) -> jnp.ndarray:
    """
    Computes the residual for the Elasticity equation:
    R_elastic = w_current - w_computed_from_pressure = 0
    """
    w_computed = compute_deformation(p_bar, shear_x_bar, shear_y_bar, kernels, phys_cfg, grid_cfg)
    
    # We want R -> 0.
    return w_bar - w_computed