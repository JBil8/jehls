import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mpcolors
import os
import sys
from src.utils.cli import get_parser, setup_run_env

def plot_simulation_results(h5_file: str, save_dir: str):
    with h5py.File(h5_file, "r") as f:
        # Extract Metadata
        mode = f.attrs.get("mode", "impact")
        
        x = f["x_grid"][:]
        mid = len(x) // 2  
        
        Force = f["Force"][:]
        hc = f["h_central"][:]
        h_min = f["h_minimum"][:]
        V = f["V"][:]
        D = f["D"][:]
        t = f["time"][:]
        residual = f["residual"][:] 
        Fx = f["Fx"][:]
        Fy = f["Fy"][:]
        
        p_snapshots = f["p_snapshots"][:]
        h_snapshots = f["h_snapshots"][:]

    # 1. Macroscopic Histories
    fig, axs = plt.subplots(4, 2, figsize=(10, 12), sharex=True)
    
    axs[0, 0].plot(t, Force, 'k-', lw=2)
    axs[0, 0].set_ylabel("Total Force")
    axs[0, 0].grid(True)
    
    axs[1, 0].plot(t, hc, 'b-', lw=2)
    axs[1, 0].set_ylabel("Central $h$")
    axs[1, 0].grid(True)

    axs[2, 0].plot(t, h_min, 'g-', lw=2)
    axs[2, 0].set_ylabel("Minimum $h$")
    axs[2, 0].grid(True)
    
    axs[3, 0].plot(t, V, 'r-', lw=2)
    axs[3, 0].axhline(0, color='gray', linestyle='--')
    axs[3, 0].set_ylabel("Velocity ($V$)")
    axs[3, 0].set_xlabel("Time")
    axs[3, 0].grid(True)

    axs[0, 1].plot(t, D, 'm-', lw=2)
    axs[0, 1].set_ylabel("Gap Thickness ($D$)")
    axs[0, 1].grid(True)

    axs[1, 1].plot(t, Fx, 'c-', lw=2)
    axs[1, 1].set_ylabel("Tangential Force $F_x$")
    axs[1, 1].grid(True)

    axs[2, 1].plot(t, Fy, 'y-', lw=2)
    axs[2, 1].set_ylabel("Tangential Force $F_y$")
    axs[2, 1].grid(True)

    axs[3, 1].plot(t, residual, 'k-', lw=2)
    axs[3, 1].set_yscale('log')
    axs[3, 1].set_ylabel("Solver Residual")
    axs[3, 1].set_xlabel("Time")
    axs[3, 1].grid(True)

    fig.suptitle(f"Macroscopic History ({mode.capitalize()} Mode)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "macroscopic_histories.png"), dpi=300)
    plt.close(fig)

    # 2. Centerline Profiles
    fig2, axs2 = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    indices = np.linspace(0, len(t) - 1, 10, dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
    
    for idx, c in zip(indices, colors):
        axs2[0].plot(x, h_snapshots[idx, :, mid], color=c, label=f"t={t[idx]:.2f}")
        axs2[1].plot(x, p_snapshots[idx, :, mid], color=c)

    axs2[0].set_ylabel("Film Thickness ($h$)")
    axs2[0].grid(True)
    axs2[0].legend(loc='upper right', bbox_to_anchor=(1.25, 1.0), fontsize='small')
    
    axs2[1].set_ylabel("Fluid Pressure ($p$)")
    axs2[1].grid(True)
    
    fig2.suptitle(f"Centerline Evolution ({mode.capitalize()} Mode)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "centerline_profiles.png"), dpi=300)
    plt.close(fig2)

    # 3. Dynamic 2D Heatmap Selection
    if mode == "impact":
        idx_snap = np.abs(V).argmin()
        title_str = "Maximum Penetration (V ≈ 0)"
    elif mode == "adhesion":
        idx_snap = np.argmin(Force)
        title_str = "Maximum Suction"
    else:  # tribology or leidenfrost
        idx_snap = -1
        title_str = "Steady State"

    fig3, axs3 = plt.subplots(1, 2, figsize=(14, 6))
    extent = [-L/2, L/2, -L/2, L/2]
    
    im1 = axs3[0].imshow(p_snapshots[idx_snap].T, extent=extent, origin='lower', cmap='plasma')
    axs3[0].set_title(f"Pressure ($p$)")
    fig3.colorbar(im1, ax=axs3[0], fraction=0.046, pad=0.04)
    
    h_min_val = np.nanmin(h_snapshots[idx_snap])
    h_max_val = np.nanmax(h_snapshots[idx_snap])
    
    im2 = axs3[1].imshow(h_snapshots[idx_snap].T, extent=extent, origin='lower', cmap='plasma', 
                         norm=mpcolors.LogNorm(vmin=max(h_min_val, 1e-6), vmax=h_max_val))
    axs3[1].set_title(f"Thickness ($h$)")
    fig3.colorbar(im2, ax=axs3[1], fraction=0.046, pad=0.04)

    fig3.suptitle(f"2D Fields at {title_str} (t = {t[idx_snap]:.3f})")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "snapshot_fields.png"), dpi=300)
    plt.close(fig3)

if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    
    target_dir = setup_run_env(args)
    data_file = os.path.join(target_dir, "data.h5")
    
    if not os.path.exists(data_file):
        print(f"Error: No simulation data found at {data_file}")
        sys.exit(1)

    L = args.L if hasattr(args, 'L') else 3.0  # Default domain size if not specified
        
    plot_simulation_results(data_file, target_dir)