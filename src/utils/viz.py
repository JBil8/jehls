import h5py
import numpy as np
import matplotlib.pyplot as plt

def compute_flux_2d(p_snap, h_snap, dx):
    """
    Computes the magnitude of the 2D fluid flux vector: q = h³ * ||∇p||
    p_snap: (N, N) pressure matrix
    h_snap: (N, N) film thickness matrix
    """
    # Compute 2D spatial gradients
    dp_dx, dp_dy = np.gradient(p_snap, dx, axis=(0, 1), edge_order=2)
    grad_p_mag = np.sqrt(dp_dx**2 + dp_dy**2)
    return (h_snap**3) * grad_p_mag

def plot_simulation_results(h5_file: str):
    """
    Plots macroscopic scalar histories and centerline cross-sections 
    of the 2D spatiotemporal fields.
    """
    with h5py.File(h5_file, "r") as f:
        # 1. Load Grids and metadata
        x = f["x_grid"][:]
        dx = x[1] - x[0]
        N = len(x)
        mid = N // 2  # Index corresponding to the centerline (y ≈ 0)
        
        # 2. Load 1D Scalar Time Series (Keys matched to io.py)
        Force = f["Force"][:]
        hc = f["h_central"][:]
        V = f["V"][:]
        D = f["D"][:]
        t = f["time"][:]
        
        # 3. Load 3D Snapshot Arrays (t, N, N)
        p_snapshots = f["p_snapshots"][:]
        h_snapshots = f["h_snapshots"][:]

    # ---------------------------------------------------------
    # Figure 1: Macroscopic Scalar Histories
    # ---------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    
    axs[0].plot(t, Force, 'k-', lw=2)
    axs[0].set_ylabel("Total Hydrodynamic Force")
    axs[0].grid(True)
    
    axs[1].plot(t, hc, 'b-', lw=2)
    axs[1].set_ylabel("Central Film Thickness ($h_c$)")
    axs[1].grid(True)
    
    axs[2].plot(t, V, 'r-', lw=2)
    axs[2].set_ylabel("Impactor Velocity ($V$)")
    axs[2].set_xlabel("Dimensionless Time")
    axs[2].grid(True)
    
    fig.suptitle("Macroscopic Kinematics & Force History")
    plt.tight_layout()

    # ---------------------------------------------------------
    # Figure 2: Centerline Profiles (Slicing the 2D fields at y = 0)
    # ---------------------------------------------------------
    fig2, axs2 = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    
    num_snaps = p_snapshots.shape[0]
    indices = np.linspace(0, num_snaps - 1, 20, dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
    
    for idx, c in zip(indices, colors):
        p_2d = p_snapshots[idx]
        h_2d = h_snapshots[idx]
        
        # Compute the full 2D flux magnitude snapshot
        # flux_2d = compute_flux_2d(p_2d, h_2d, dx)
        
        # Extract 1D slices along the horizontal centerline (y = mid)
        p_slice = p_2d[:, mid]
        h_slice = h_2d[:, mid]
        # flux_slice = flux_2d[:, mid]
        
        label = f"t = {t[idx]:.3f}"
        axs2[0].plot(x, h_slice, color=c, label=label)
        axs2[1].plot(x, p_slice, color=c)
        # axs2[2].plot(x, flux_slice, color=c)

    axs2[0].set_ylabel("Film Thickness ($h$) [y=0 Slice]")
    axs2[0].legend()
    axs2[0].grid(True)
    
    axs2[1].set_ylabel("Fluid Pressure ($p$) [y=0 Slice]")
    axs2[1].grid(True)
    axs2[1].set_ylim(0, 1.0)
    
    # axs2[2].set_ylabel("Flux Magnitude ($||q||$) [y=0 Slice]")
    # axs2[2].set_xlabel("Spatial Coordinate ($x$)")
    # axs2[2].grid(True)
    
    fig2.suptitle("Centerline Spatial Profiles Over Time")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Point directly to your GPU cluster output path
    plot_simulation_results("results/gpu_simulation_output.h5")