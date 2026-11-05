import os
import sys

import h5py
import jax
import jax.numpy as jnp
import matplotlib.colors as mpcolors
import matplotlib.pyplot as plt
import numpy as np

# Allow running this file directly from any directory
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from src.physics.elasticity import (
    compute_deformation,
    elastic_green_space,
    precompute_elastic_kernels,
)
from src.utils.cli import get_parser, setup_run_env

jax.config.update("jax_enable_x64", True)


def build_grid_scalar_indices(args, n_scalars: int, n_grids: int) -> list[int]:
    """
    Resolves the scalar index of each saved grid snapshot from the recording schedule.

    Grids are saved at chunk boundaries only (every grid_save_interval chunks plus the
    final chunk), and each executed chunk appends exactly chunk_size scalar entries, so
    an early break is detected from n_scalars. Falls back to the uniform assumption when
    the schedule does not reproduce n_grids (e.g. viz launched with different args).
    """
    chunk_size = args.chunk_size
    n_chunks_run = n_scalars // chunk_size
    num_chunks_total = args.NT_total // chunk_size
    save_chunks = [
        c
        for c in range(n_chunks_run)
        if c % args.grid_save_interval == 0 or c == num_chunks_total - 1
    ]
    if len(save_chunks) == n_grids:
        return [(c + 1) * chunk_size - 1 for c in save_chunks]
    return [int(k * (n_scalars - 1) / max(1, n_grids - 1)) for k in range(n_grids)]


def plot_simulation_results(h5_file: str, save_dir: str, mode: str, args) -> None:
    L = args.L
    with h5py.File(h5_file, "r") as f:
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

    # Elastic deformation is computed from the stored pressure via the
    # Boussinesq operator -- exactly what the engine evaluates -- instead of
    # the subtractive h - shape - D reconstruction, which silently leaves a
    # roughness residue whenever the regenerated topography does not match
    # the run bit-for-bit (seed is unhashed; roughness code drift; legacy runs).
    n = len(x)
    dx = x[1] - x[0]
    if n <= 4096:
        k_fft = precompute_elastic_kernels(n, dx)
    else:
        # Float64 padded FFTs would need ~25 GB at N=16384; build the kernel
        # once and downcast (complex64) for plotting-grade precision.
        k_fft = jnp.fft.rfft2(elastic_green_space(n, dx).astype(jnp.float32))
    p_dtype = jnp.float32 if k_fft.dtype == jnp.complex64 else jnp.float64

    n_scalars = len(t)
    n_grids = len(p_snapshots)
    grid_scalar_indices = build_grid_scalar_indices(args, n_scalars, n_grids)

    # 1. Macroscopic Histories
    fig, axs = plt.subplots(4, 2, figsize=(10, 12), sharex=True)

    axs[0, 0].plot(t, Force, "k-", lw=2)
    axs[0, 0].set_ylabel("Total Force")
    axs[0, 0].grid(True)

    axs[1, 0].plot(t, hc, "b-", lw=2)
    axs[1, 0].set_ylabel("Central $h$")
    axs[1, 0].grid(True)

    axs[2, 0].plot(t, h_min, "g-", lw=2)
    axs[2, 0].set_ylabel("Minimum $h$")
    axs[2, 0].grid(True)

    axs[3, 0].plot(t, V, "r-", lw=2)
    axs[3, 0].axhline(0, color="gray", linestyle="--")
    axs[3, 0].set_ylabel("Velocity ($V$)")
    axs[3, 0].set_xlabel("Time")
    axs[3, 0].grid(True)

    axs[0, 1].plot(t, D, "m-", lw=2)
    axs[0, 1].set_ylabel("Gap Thickness ($D$)")
    axs[0, 1].grid(True)

    axs[1, 1].plot(t, Fx, "c-", lw=2)
    axs[1, 1].set_ylabel("Tangential Force $F_x$")
    axs[1, 1].grid(True)

    axs[2, 1].plot(t, Fy, "y-", lw=2)
    axs[2, 1].set_ylabel("Tangential Force $F_y$")
    axs[2, 1].grid(True)

    axs[3, 1].plot(t, residual, "k-", lw=2)
    axs[3, 1].set_yscale("log")
    axs[3, 1].set_ylabel("Solver Residual")
    axs[3, 1].set_xlabel("Time")
    axs[3, 1].grid(True)

    fig.suptitle(f"Macroscopic History ({mode.capitalize()} Mode)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "macroscopic_histories.png"), dpi=300)
    plt.close(fig)

    # 2. Centerline Profiles
    fig2, axs2 = plt.subplots(3, 1, figsize=(8, 15), sharex=True)
    grid_indices = np.linspace(0, n_grids - 1, 20, dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, len(grid_indices)))

    for idx_grid, c in zip(grid_indices, colors, strict=True):
        # Map grid index back to scalar index to get the correct timestamp
        idx_scalar = grid_scalar_indices[idx_grid]

        w = compute_deformation(
            np.asarray(p_snapshots[idx_grid]).astype(p_dtype), k_fft
        )
        deformation = np.asarray(w)[:, mid]

        axs2[0].plot(
            x, h_snapshots[idx_grid, :, mid], color=c, label=f"t={t[idx_scalar]:.2f}"
        )
        axs2[1].plot(x, p_snapshots[idx_grid, :, mid], color=c)

        axs2[2].plot(x, deformation, color=c)

    axs2[0].set_ylabel("Film Thickness ($h$)")
    axs2[0].legend(loc="upper right", bbox_to_anchor=(1.25, 1.0), fontsize="small")

    axs2[1].set_ylabel("Fluid Pressure ($p$)")
    axs2[2].set_ylabel("Elastic Deformation ($w$)")

    # axs2[0].set_xlim([-1.5, 1.5])
    if mode != "adhesion" and mode != "leidenfrost":
        axs2[0].set_xlim([-L / 2, L / 2])
        axs2[1].set_xlim([-L / 2, L / 2])
        axs2[0].set_ylim([0, 0.1])
    else:
        axs2[0].set_ylim([0, 1.0])

    fig2.suptitle(f"Centerline Evolution ({mode.capitalize()} Mode)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "centerline_profiles.png"), dpi=300)
    plt.close(fig2)

    # save the fluid pressure and film thickness snapshots
    # as csv files for the last time step
    np.savetxt(
        os.path.join(save_dir, "p_snapshot.csv"),
        np.column_stack([x, p_snapshots[-1, :, mid]]),
        delimiter=",",
    )
    np.savetxt(
        os.path.join(save_dir, "h_snapshot.csv"),
        np.column_stack([x, h_snapshots[-1, :, mid]]),
        delimiter=",",
    )

    # 3. Dynamic 2D Heatmap Selection
    if mode == "impact":
        idx_scalar = np.argmin(D)
        title_str = "Maximum Penetration (Min D)"
    elif mode == "adhesion":
        idx_scalar = np.argmin(Force)
        title_str = "Maximum Suction"
    else:
        idx_scalar = n_scalars - 1
        title_str = "Steady State"

    # Map the scalar condition index to the nearest saved grid index
    idx_grid = int(np.argmin(np.abs(np.asarray(grid_scalar_indices) - idx_scalar)))
    idx_scalar = grid_scalar_indices[idx_grid]
    print(f"Selected t={t[idx_scalar]:.3f} (grid {idx_grid}) for 2D visualization.")
    # Shared y axis (identical spatial extent) with no horizontal gaps; the
    # per-panel colorbars stay because the three fields use different norms
    fig3, axs3 = plt.subplots(
        1, 3, figsize=(18, 5), sharey=True, gridspec_kw={"wspace": 0.0}
    )
    extent = [-L / 2, L / 2, -L / 2, L / 2]

    p_snap = p_snapshots[idx_grid]
    h_snap = h_snapshots[idx_grid]

    p_plot = p_snap.T
    h_plot = h_snap.T

    # Compute numerical gradients
    dp_dx, dp_dy = np.gradient(p_plot, dx, dx)

    # Compute flux vectors (sliding is in the x-direction)
    beta_sliding = args.beta_sliding
    stokes = args.stokes
    qx = -stokes * h_plot**3 * dp_dx + beta_sliding * h_plot
    qy = -stokes * h_plot**3 * dp_dy
    q_mag = np.sqrt(qx**2 + qy**2)

    # Plot Pressure
    im1 = axs3[0].imshow(p_plot, extent=extent, origin="lower", cmap="plasma")
    axs3[0].set_title("Pressure ($p$)")
    axs3[0].set_xlim([-L / 3, L / 3])
    axs3[0].set_ylim([-L / 3, L / 3])
    fig3.colorbar(im1, ax=axs3[0], fraction=0.046, pad=0.04)

    # Plot Thickness
    h_min_val = np.nanmin(h_snap)
    h_max_val = np.nanmax(h_snap)
    im2 = axs3[1].imshow(
        h_plot,
        extent=extent,
        origin="lower",
        cmap="plasma",
        norm=mpcolors.LogNorm(vmin=max(h_min_val, 1e-6), vmax=h_max_val),
    )
    axs3[1].set_title("Thickness ($h$)")
    axs3[1].set_xlim([-L / 3, L / 3])
    axs3[1].set_ylim([-L / 3, L / 3])
    fig3.colorbar(im2, ax=axs3[1], fraction=0.046, pad=0.04)

    # # Plot Flow Intensity
    im3 = axs3[2].imshow(
        q_mag,
        extent=extent,
        origin="lower",
        cmap="plasma",
        norm=mpcolors.LogNorm(vmin=max(np.nanmin(q_mag), 1e-8), vmax=np.nanmax(q_mag)),
    )

    # # Generate spatial grid for quiver
    # X, Y = np.meshgrid(x, x, indexing="ij")

    # Downsample by a factor of 32 to make arrows legible
    # stride = h_snap.shape[0] // 32
    # axs3[2].quiver(
    #     X[::stride, ::stride],
    #     Y[::stride, ::stride],
    #     qx[::stride, ::stride]
    #     / np.sqrt(qx[::stride, ::stride] ** 2 + qy[::stride, ::stride] ** 2),
    #     qy[::stride, ::stride]
    #     / np.sqrt(qx[::stride, ::stride] ** 2 + qy[::stride, ::stride] ** 2),
    #     color="cyan",
    #     pivot="mid",
    #     scale_units="xy",
    # )
    axs3[2].set_title("Flow Intensity ($|q|$)")
    axs3[2].set_xlim([-L / 3, L / 3])
    axs3[2].set_ylim([-L / 3, L / 3])
    fig3.colorbar(im3, ax=axs3[2], fraction=0.046, pad=0.04)

    # Shared y axis: tick labels only on the leftmost panel
    axs3[1].tick_params(labelleft=False)
    axs3[2].tick_params(labelleft=False)

    fig3.suptitle(f"2D Fields at {title_str} (t = {t[idx_scalar]:.3f})")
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

    plot_simulation_results(data_file, target_dir, mode=args.scenario, args=args)
