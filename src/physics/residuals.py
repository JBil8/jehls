import jax.numpy as jnp
from typing import Tuple

from .elasticity import compute_elastic_residual
from .lubrication import compute_reynolds_residual
from ..geometry import get_sphere_parabola, get_trajectory_z

def compute_global_residual(
    state_curr,
    state_prev,
    phys_cfg,
    grid_cfg,
    kernels
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Computes residuals for (w, p, D).
    """
    # 1. Unpack
    w, p, D = state_curr.w_normal, state_curr.p, state_curr.D
    w_old, D_old = state_prev.w_normal, state_prev.D
    dt = phys_cfg.dt # This is dimensionless dt_bar
    
    # 2. Geometry & Gap Height
    # Static shape (r^2/2)
    parabola = get_sphere_parabola(grid_cfg)
    
    # Gap Equation: h = D + r^2/2 - w
    # Note: D is the gap center position variable.
    h = D + parabola - w
    h_old = D_old + parabola - w_old
    
    # 3. Solver Switch: Force vs Displacement Control
    if phys_cfg.control_mode == 0: # Displacement Control (Paper Mode)
        # In this mode, D is prescribed by the trajectory function z(t).
        # We enforce D to match this target via a dummy residual.
        
        # Current time t_{n+1}
        t_curr = state_prev.t + dt
        
        # Get target z_bar(t)
        # We need z0_bar. We can compute it from phys_cfg or store it.
        # Let's assume phys_cfg has z_initial and dc.
        z0_bar = phys_cfg.z_initial / phys_cfg.dc
        target_D = get_trajectory_z(t_curr, z0_bar)
        
        # Residual: D_solved - D_target = 0
        # The Newton solver will trivially set D = target_D.
        res_D = D - target_D
        
    else: # Force Control
        # Residual: F_fluid - F_target = 0
        force_fluid = jnp.sum(p) * grid_cfg.dx**2
        res_D = force_fluid - phys_cfg.target_load

    # 4. Elasticity Residual (w - K*p = 0)
    # We pass None for shear because we are ignoring it for the paper repro
    res_w = compute_elastic_residual(
        w, p, None, None, kernels, phys_cfg, grid_cfg
    )

    # 5. Reynolds Residual (Flux - Squeeze = 0)
    res_p = compute_reynolds_residual(p, h, h_old, dt, phys_cfg, grid_cfg)

    return res_w, res_p, res_D