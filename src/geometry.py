import jax.numpy as jnp
from typing import NamedTuple, Tuple

class DimensionalSystem(NamedTuple):
    """
    Physical parameters of the system.
    Defaults matching Liu et al. (2022)[cite: 204, 205].
    """
    R: float = 1e-3       # Sphere Radius (m) [cite: 205]
    E_star: float = 4e6   # Effective Modulus (Pa) [cite: 204]
    eta_0: float = 0.1    # Viscosity (Pa s) [cite: 204]
    v_0: float = 0.1e-3   # Impact Velocity (m/s) [cite: 203]
    z_initial: float = 140e-6 # Initial absolute release height (m) [cite: 217]
    
    # Characteristic deformation scale (dc)
    # The paper defines dc = v0 * tc. Often dc is chosen as a reference length 
    # like 10um or derived from v0. 
    # Here we default to the paper's value for the experiment.
    dc: float = 10e-6     # [cite: 205]

def get_dimensionless_groups(phys: DimensionalSystem) -> Tuple[float, float]:
    """
    Calculates the two key dimensionless numbers: beta and z0_bar.
    
    Ref: Liu et al. (2022) Eq 8e and Eq 8f[cite: 166].
    beta = (E* * dc^(5/2)) / (6 * pi * eta * v0 * R^(3/2))
    z0_bar = z_initial / dc
    """
    R, E, eta, v0, z_ini, dc = phys.R, phys.E_star, phys.eta_0, phys.v_0, phys.z_initial, phys.dc
    
    # Eq 8e: beta definition [cite: 166]
    beta = (E * dc**2.5) / (6 * jnp.pi * eta * v0 * R**1.5)
    
    # Eq 8f: Normalized initial height [cite: 166]
    z0_bar = z_ini / dc
    
    return beta, z0_bar

def physical_to_dimensionless(grid_cfg, phys_cfg: DimensionalSystem) -> Tuple[float, float]:
    """
    Converts physical grid parameters (L, dx) to dimensionless ones.
    
    Scaling:
    r_bar = r / sqrt(R * dc)  [cite: 123]
    """
    # Scaling length for radial/spatial coordinate
    scale_length = jnp.sqrt(phys_cfg.R * phys_cfg.dc)
    
    # Normalized Grid Dimensions
    L_bar = grid_cfg.L / scale_length
    dx_bar = grid_cfg.dx / scale_length
    
    return L_bar, dx_bar

def get_sphere_parabola(grid_cfg) -> jnp.ndarray:
    """
    Returns the dimensionless static shape profile: r_bar^2 / 2.
    
    This represents the gap shape assuming the sphere tip is at z=0.
    The domain is centered at (0,0).
    """
    N = grid_cfg.N
    dx = grid_cfg.dx # This MUST be the dimensionless dx (dx_bar)
    
    # Create centered coordinate system
    # We want (0,0) to be exactly in the center of the grid.
    # Indices: 0, 1, ... N-1
    # Center index: (N-1)/2
    
    # Coordinates range from -L_bar/2 to L_bar/2
    indices = jnp.arange(N, dtype=jnp.float64)
    center_idx = (N - 1) / 2.0
    
    # 1D coordinate vector
    coords = (indices - center_idx) * dx
    
    # 2D Meshgrid
    X, Y = jnp.meshgrid(coords, coords)
    
    # Dimensionless Parabolic Approximation: r_bar^2 / 2
    # Ref: Eq 8c [cite: 162] -> h_bar = z_bar + r_bar^2/2 - w_bar
    parabola = (X**2 + Y**2) / 2.0
    
    return parabola

def get_trajectory_z(t_bar: float, z0_bar: float) -> float:
    """
    Helper for Displacement Control mode.
    Returns the prescribed position z_bar(t) based on the impact test.
    
    Ref: Eq 8c & 8d 
    z_bar(t) = z0_bar - t       for t < 1 (Loading)
    z_bar(t) = z0_bar - 1       for t >= 1 (Holding)
    """
    # Using jnp.where to make it differentiable/JIT-compatible
    # condition: t < 1.0
    is_loading = t_bar < 1.0
    
    z_pos = jnp.where(is_loading, 
                      z0_bar - t_bar, 
                      z0_bar - 1.0)
    
    return z_pos