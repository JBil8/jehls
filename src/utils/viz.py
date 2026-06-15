import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mpcolors
import os

def plot_simulation_results(h5_file: str):
    """
    Plots macroscopic scalar histories, centerline cross-sections, 
    and 2D heatmaps at the point of velocity reversal.
    """

    os.makedirs("figures", exist_ok=True)

    with h5py.File(h5_file, "r") as f:
        # Load Grids and metadata
        x = f["x_grid"][:]
        dx = x[1] - x[0]
        N = len(x)
        mid = N // 2  
        
        # Load 1D Scalar Time Series
        Force = f["Force"][:]
        hc = f["h_central"][:]
        h_min = f["h_minimum"][:]  # Newly added minimum film thickness
        V = f["V"][:]
        D = f["D"][:]
        t = f["time"][:]
        residual = f["residual"][:] 
        Fx = f["Fx"][:]
        Fy = f["Fy"][:]
        
        # Load 3D Snapshot Arrays (t, N, N)
        p_snapshots = f["p_snapshots"][:]
        h_snapshots = f["h_snapshots"][:]

    # ---------------------------------------------------------
    # Figure 1: Macroscopic Scalar Histories
    # ---------------------------------------------------------
    fig, axs = plt.subplots(4, 2, figsize=(8, 12), sharex=True)
    
    axs[0, 0].plot(t, Force, 'k-', lw=2)
    axs[0, 0].set_ylabel("Total Force")
    axs[0, 0].grid(True)
    
    axs[1, 0].plot(t, hc, 'b-', lw=2)
    axs[1, 0].set_ylabel("Central $h$ ($h_c$)")
    axs[1, 0].grid(True)
    # axs[1, 0].set_ylim(0, 1)  

    axs[2, 0].plot(t, h_min, 'g-', lw=2)
    axs[2, 0].set_ylabel("Minimum $h$ ($h_{min}$)")
    axs[2, 0].grid(True)
    # axs[2, 0].set_ylim(0, 1) 
    
    axs[3, 0].plot(t, V, 'r-', lw=2)
    axs[3, 0].axhline(0, color='gray', linestyle='--') # 0-velocity reference line
    axs[3, 0].set_ylabel("Impactor Velocity ($V$)")
    axs[3, 0].set_xlabel("Dimensionless Time")
    axs[3, 0].grid(True)
    # axs[3, 0].set_ylim(-1.5, 1.5)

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
    axs[3, 1].set_ylabel("Linear Solver Residual")
    axs[3, 1].set_xlabel("Dimensionless Time")
    axs[3, 1].grid(True)

    fig.suptitle("Macroscopic Kinematics & Force History")
    plt.tight_layout()
    plt.savefig("figures/macroscopic_histories.png", dpi=300)
    plt.close(fig)

    # ---------------------------------------------------------
    # Figure 2: Centerline Profiles (Slicing the 2D fields at y = 0)
    # ---------------------------------------------------------
    fig2, axs2 = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    
    num_snaps = p_snapshots.shape[0]
    indices = np.linspace(0, num_snaps - 1, 10, dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
    p_max = np.max(p_snapshots)
    p_min = np.min(p_snapshots)
    
    for idx, c in zip(indices, colors):
        p_slice = p_snapshots[idx, :, mid]
        h_slice = h_snapshots[idx, :, mid]
        
        label = f"t = {t[idx]:.3f}"
        axs2[0].plot(x, h_slice, color=c, label=label)
        axs2[1].plot(x, p_slice, color=c)

    axs2[0].set_ylabel("Film Thickness ($h$) [y=0 Slice]")
    axs2[0].legend()
    axs2[0].grid(True)
    # axs2[0].set_ylim(0, 1)  
    
    axs2[1].set_ylabel("Fluid Pressure ($p$) [y=0 Slice]")
    axs2[1].grid(True)
    p_min = np.nanmin(p_snapshots)
    p_max = np.nanmax(p_snapshots)
    axs2[1].set_ylim(p_min - 0.1 * abs(p_min), p_max + 0.1 * abs(p_max))
    # axs2[1].set_ylim(0, 1)
    
    fig2.suptitle("Centerline Spatial Profiles Over Time")
    plt.tight_layout()
    plt.savefig("figures/centerline_profiles.png", dpi=300)
    plt.close(fig2)

    # ---------------------------------------------------------
    # Figure 3: Spatial Heatmaps at Rebound (V ≈ 0)
    # ---------------------------------------------------------
    idx_rev = np.abs(V).argmin()
    
    fig3, axs3 = plt.subplots(1, 2, figsize=(14, 6))
    extent = [x[0], x[-1], x[0], x[-1]]
    
    # Pressure Heatmap
    im1 = axs3[0].imshow(p_snapshots[idx_rev].T, extent=extent, origin='lower', cmap='plasma')
    axs3[0].set_title(f"Fluid Pressure ($p$) at t = {t[idx_rev]:.3f}")
    axs3[0].set_xlabel("x")
    axs3[0].set_ylabel("y")
    fig3.colorbar(im1, ax=axs3[0], fraction=0.046, pad=0.04)
    
    
    # Film Thickness Heatmap
    im2 = axs3[1].imshow(h_snapshots[idx_rev].T, extent=extent, origin='lower', cmap='plasma', 
                         norm=mpcolors.LogNorm(vmin=np.nanmin(h_snapshots[idx_rev]), vmax=np.nanmax(h_snapshots[idx_rev])))
    print(f"h_snapshots smallest value at rebound: {np.nanmin(h_snapshots[idx_rev]):.2e}")
    axs3[1].set_title(f"Film Thickness ($h$) at t = {t[idx_rev]:.3f}")
    axs3[1].set_xlabel("x")
    # colorbar in log scale for better visibility of thin regions
    fig3.colorbar(im2, ax=axs3[1], fraction=0.046, pad=0.04)

    fig3.suptitle("2D Fields at Velocity Reversal")
    plt.tight_layout()
    
    plt.savefig("figures/velocity_reversal_fields.png", dpi=300)
    plt.close(fig3)

if __name__ == "__main__":
    plot_simulation_results("results/gpu_simulation_output.h5")