import os
import sys

import h5py
import matplotlib.colors as mpcolors
import matplotlib.pyplot as plt
import numpy as np

from src.utils.cli import get_parser, setup_run_env


def plot_simulation_results(h5_file: str, save_dir: str, mode: str = "impact"):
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

    N_scalars = len(t)
    N_grids = len(p_snapshots)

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
    fig2, axs2 = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    grid_indices = np.linspace(0, N_grids - 1, 30, dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, len(grid_indices)))

    for idx_grid, c in zip(grid_indices, colors, strict=True):
        # Map grid index back to scalar index to get the correct timestamp
        idx_scalar = min(int((idx_grid / N_grids) * N_scalars), N_scalars - 1)
        axs2[0].plot(
            x, h_snapshots[idx_grid, :, mid], color=c, label=f"t={t[idx_scalar]:.2f}"
        )
        axs2[1].plot(x, p_snapshots[idx_grid, :, mid], color=c)

    axs2[0].set_ylabel("Film Thickness ($h$)")
    axs2[0].grid(True)
    axs2[0].legend(loc="upper right", bbox_to_anchor=(1.25, 1.0), fontsize="small")

    axs2[1].set_ylabel("Fluid Pressure ($p$)")
    axs2[1].grid(True)

    # axs2[0].set_xlim([-1.5, 1.5])
    if mode != "adhesion" and mode != "leidenfrost":
        axs2[0].set_xlim([-1.5, 1.5])
        axs2[1].set_xlim([-1.5, 1.5])
        axs2[0].set_ylim([0, 0.5])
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
        idx_scalar = N_scalars - 1
        title_str = "Steady State"

    # Map the scalar condition index to the nearest saved grid index
    idx_grid = min(int((idx_scalar / N_scalars) * N_grids), N_grids - 1)
    print(
        f"Selected snapshot at t={t[idx_scalar]:.3f} (grid index {idx_grid}) for 2D visualization."
    )
    fig3, axs3 = plt.subplots(1, 2, figsize=(14, 6))
    extent = [-L / 2, L / 2, -L / 2, L / 2]

    im1 = axs3[0].imshow(
        p_snapshots[idx_grid].T, extent=extent, origin="lower", cmap="plasma"
    )
    axs3[0].set_title("Pressure ($p$)")
    fig3.colorbar(im1, ax=axs3[0], fraction=0.046, pad=0.04)

    h_min_val = np.nanmin(h_snapshots[idx_grid])
    h_max_val = np.nanmax(h_snapshots[idx_grid])

    im2 = axs3[1].imshow(
        h_snapshots[idx_grid].T,
        extent=extent,
        origin="lower",
        cmap="plasma",
        norm=mpcolors.LogNorm(vmin=max(h_min_val, 1e-6), vmax=h_max_val),
    )
    axs3[1].set_title("Thickness ($h$)")
    fig3.colorbar(im2, ax=axs3[1], fraction=0.046, pad=0.04)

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

    L = args.L if hasattr(args, "L") else 3.0
    scenario = args.scenario if hasattr(args, "scenario") else "impact"
    plot_simulation_results(data_file, target_dir, mode=scenario)
