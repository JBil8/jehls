import matplotlib.pyplot as plt
import jax.numpy as jnp
from typing import List

def get_radial_slice(field_2d, grid_cfg):
    """
    Extracts a 1D slice from the center of the 2D field.
    Returns (radius_axis, field_1d).
    Assumes field is centered at (N/2, N/2).
    """
    N = grid_cfg.N
    dx = grid_cfg.dx
    center_idx = N // 2
    
    # Create radial axis starting from 0 to L/2
    # We take the right half of the center row
    r_axis = jnp.arange(N - center_idx) * dx
    field_slice = field_2d[center_idx, center_idx:]
    
    return r_axis, field_slice

def plot_paper_reproduction(state, history_D, history_F, times, grid_cfg, save_path=None):
    """
    Generates a summary plot matching Liu et al. Fig 4/7.
    """
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Indenter Trajectory (D vs t)
    ax[0].plot(times, history_D, linewidth=2)
    ax[0].set_xlabel("Dimensionless Time")
    ax[0].set_ylabel("Gap Position D")
    ax[0].set_title("Indenter Trajectory")
    ax[0].grid(True, alpha=0.3)
    
    # 2. Force History (F vs t)
    ax[1].plot(times, history_F, color='orange', linewidth=2)
    ax[1].set_xlabel("Dimensionless Time")
    ax[1].set_ylabel("Total Force (Load)")
    ax[1].set_title("Force Response")
    ax[1].grid(True, alpha=0.3)
    
    # 3. Final Pressure Profile (p vs r)
    r, p = get_radial_slice(state.p, grid_cfg)
    ax[2].plot(r, p, color='green', linewidth=2, label=f"t={state.t:.2f}")
    ax[2].set_xlabel("Radius r (Dimensionless)")
    ax[2].set_ylabel("Pressure p")
    ax[2].set_title("Final Pressure Profile")
    ax[2].legend()
    ax[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()

def plot_field_2d(field, title="Field"):
    """Quick debug visualization for 2D fields."""
    plt.figure()
    plt.imshow(field, origin='lower', cmap='viridis')
    plt.colorbar()
    plt.title(title)
    plt.show()