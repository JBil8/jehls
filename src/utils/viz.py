import h5py
import numpy as np
import matplotlib.pyplot as plt

def compute_flux(p, h, dr):
    """Computes radial fluid flux q = h^3 * (dp/dr)."""
    dp_dr = np.gradient(p, dr, axis=-1, edge_order=2)
    return (h**3) * dp_dr

def plot_simulation_results(h5_file: str, group_path: str = "/", exponent: float = 2.0):
    """
    Plots macroscopic scalars and spatiotemporal fields from the HDF5 file.
    group_path: e.g., 'Stokes_1000.0/Shape_2.0' for parametric studies, or '/' for single runs.
    """
    with h5py.File(h5_file, "r") as f:
        # Load Grids
        r = f["r_grid"][:]
        dr = r[1] - r[0]
        
        node = f[group_path] if group_path != "/" else f
        
        # Load Scalars
        Force = node["Force"][:]
        hc = node["Central_h"][:]
        V = node["V"][:]
        
        # Trim time array to match early termination if applicable
        t = f["time_grid"][:len(V)]
        
        # Load Snapshots
        w_snap = node["w_snapshots"][:]
        p_snap = node["p_snapshots"][:]
        D_snap = node["D_snapshots"][:]

    # ---------------------------------------------------------
    # Figure 1: Macroscopic Scalars
    # ---------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    
    axs[0].plot(t, Force, 'k-', lw=2)
    axs[0].set_ylabel("Total Force")
    axs[0].grid(True)
    
    axs[1].plot(t, hc, 'b-', lw=2)
    axs[1].set_ylabel("Central Thickness ($h_c$)")
    axs[1].grid(True)
    
    axs[2].plot(t, V, 'r-', lw=2)
    axs[2].set_ylabel("Velocity ($V$)")
    axs[2].set_xlabel("Time")
    axs[2].grid(True)
    
    fig.suptitle(f"Macroscopic Dynamics ({group_path})")
    plt.tight_layout()

    # ---------------------------------------------------------
    # Figure 2: Spatial Fields (Deformation, Pressure, Flux)
    # ---------------------------------------------------------
    fig2, axs2 = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    
    # Select 5 evenly spaced snapshots for visualization
    num_snaps = w_snap.shape[0]
    indices = np.linspace(0, num_snaps - 1, 5, dtype=int)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
    
    for idx, c in zip(indices, colors):
        w = w_snap[idx]
        p = p_snap[idx]
        D = D_snap[idx]
        
        # Reconstruct h based on geometry
        h = D + 0.5 * r**exponent - w
        
        # Calculate flux
        flux = compute_flux(p, h, dr)
        
        label = f"Snap {idx}"
        axs2[0].plot(r, w, color=c, label=label)
        axs2[1].plot(r, p, color=c)
        axs2[2].plot(r, flux, color=c)

    axs2[0].set_ylabel("Elastic Deformation ($w$)")
    axs2[0].legend()
    axs2[0].grid(True)
    
    axs2[1].set_ylabel("Pressure ($p$)")
    axs2[1].grid(True)
    
    axs2[2].set_ylabel("Fluid Flux ($q$)")
    axs2[2].set_xlabel("Radial Distance ($r$)")
    axs2[2].grid(True)
    
    fig2.suptitle(f"Spatial Fields Over Time ({group_path})")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_simulation_results("parametric_study.h5", group_path="Stokes_1000.0/Shape_2.0", exponent=2.0)