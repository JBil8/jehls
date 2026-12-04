import os
import sys

# JAX reads the precision flag at import time; set it before ``import jax`` so
# ``src.constants`` builds float64 arrays (see docs/design/gotchas.rst).
os.environ.setdefault("JAX_ENABLE_X64", "True")

import h5py
import jax
import matplotlib.colors as mpcolors
import matplotlib.pyplot as plt
import numpy as np

# Allow running this file directly from any directory
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from config import GridConfig, PatternConfig, ShapeConfig
from src.geometry import compute_dynamic_shape
from src.physics.initialization import setup_domain
from src.utils.cli import config_from_attrs, get_parser, setup_run_env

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
        x_shift = f["x_shift"][:]

        # Deterministic topography for the subtractive deformation
        # reconstruction. The gap obeys h = D + shape + w with shape = base
        # geometry + roughness + pattern (at the recorded x_shift), all
        # regenerated from the run parameters stored in the h5 attributes --
        # no elastic FFT in the plotting path (O(N^2) memory at any N). The
        # plotted deformation is the pure macroscopic w: pattern and
        # roughness are removed exactly (validated to machine precision
        # against the Boussinesq FFT on run_01900a). Caveat: runs whose
        # shape code drifted since execution, or pre-attribute legacy files,
        # leave a topography residue in the curve.
        a = f.attrs
        grid_cfg = GridConfig(N=len(x), L=float(a.get("grid_L", args.L)))
        shape_cfg = config_from_attrs(a, ShapeConfig, "shape")
        pattern_cfg = config_from_attrs(a, PatternConfig, "pattern")
        _x, X, Y, _base_shape, static_shape, _k_fft_unused = setup_domain(
            grid_cfg, shape_cfg, jax.random.PRNGKey(int(f.attrs.get("sim_seed", 0)))
        )

    dx = x[1] - x[0]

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

        # Gap snapshots are end-of-step fields while the recorded D is
        # start-of-step: pair with the next step's D to avoid the v*dt offset
        d_end = D[min(idx_scalar + 1, n_scalars - 1)]
        shape_l = compute_dynamic_shape(
            X, Y, static_shape, x_shift[idx_scalar], pattern_cfg
        )
        w = h_snapshots[idx_grid] - d_end - shape_l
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
        _title_str = "Maximum Penetration (Min D)"
    elif mode == "adhesion":
        idx_scalar = np.argmin(Force)
        _title_str = "Maximum Suction"
    else:
        idx_scalar = n_scalars - 1
        _title_str = "Steady State"

    # Map the scalar condition index to the nearest saved grid index
    idx_grid = int(np.argmin(np.abs(np.asarray(grid_scalar_indices) - idx_scalar)))
    idx_scalar = grid_scalar_indices[idx_grid]
    print(f"Selected t={t[idx_scalar]:.3f} (grid {idx_grid}) for 2D visualization.")
    # Shared y axis (identical spatial extent) with no horizontal gaps; the
    # per-panel colorbars stay because the three fields use different norms
    # 1. Create a boolean mask (or index slice) for the visible [-L/3, L/3] region
    # Assuming x is your 1D grid array spanning [-L/2, L/2]:
    mask = (x >= -L / 3) & (x <= L / 3)
    idx = np.where(mask)[0]
    sl = slice(idx[0], idx[-1] + 1)

    # Exact extent of the sliced array (avoids sub-pixel alignment shifts)
    x_sub = x[sl]
    extent_sub = [
        x_sub[0] - dx / 2,
        x_sub[-1] + dx / 2,
        x_sub[0] - dx / 2,
        x_sub[-1] + dx / 2,
    ]
    p_snap = p_snapshots[idx_grid]
    h_snap = h_snapshots[idx_grid]

    # Gradients on the full native (x, y) arrays: axis 0 = x (sliding
    # direction), axis 1 = y. Transpose only the scalar magnitude for imshow.
    dp_dx, dp_dy = np.gradient(p_snap, dx, dx)
    qx = -args.stokes * h_snap**3 * dp_dx + args.beta_sliding * h_snap
    qy = -args.stokes * h_snap**3 * dp_dy
    q_mag = np.sqrt(qx**2 + qy**2).T

    p_plot = p_snap.T
    h_plot = h_snap.T

    # 2. Slice the 2D fields to the visible window
    p_sub = p_plot[sl, sl]
    h_sub = h_plot[sl, sl]
    q_sub = q_mag[sl, sl]

    fig3, axs3 = plt.subplots(
        1, 3, figsize=(12, 5 * 2 / 3), sharey=True, gridspec_kw={"wspace": 0.0}
    )

    # Plot Pressure (vmin/vmax now automatically match p_sub)
    im1 = axs3[0].imshow(p_sub, extent=extent_sub, origin="lower", cmap="inferno")
    axs3[0].set_ylabel("y")
    axs3[0].set_xlabel("x")
    fig3.colorbar(im1, ax=axs3[0], fraction=0.046, pad=0.04, label="Pressure ($p$)")

    # Plot Thickness
    im2 = axs3[1].imshow(
        h_sub,
        extent=extent_sub,
        origin="lower",
        cmap="inferno",
        norm=mpcolors.LogNorm(vmin=max(np.nanmin(h_sub), 1e-6), vmax=np.nanmax(h_sub)),
    )
    axs3[1].set_xlabel("x")
    fig3.colorbar(im2, ax=axs3[1], fraction=0.046, pad=0.04, label="Thickness ($h$)")

    # Plot Flow Intensity
    im3 = axs3[2].imshow(
        q_sub,
        extent=extent_sub,
        origin="lower",
        cmap="inferno",
        norm=mpcolors.LogNorm(vmin=max(np.nanmin(q_sub), 1e-8), vmax=np.nanmax(q_sub)),
    )
    axs3[2].set_xlabel("x")
    fig3.colorbar(
        im3, ax=axs3[2], fraction=0.046, pad=0.04, label="Flow Intensity ($|q|$)"
    )

    # Sparse quivers showing flow DIRECTION only (unit vectors), ~n_arrows**2
    # arrows regardless of N. Positions use indexing="ij" because the fields
    # are axis0=x (see grid_coords); the default "xy" meshgrid would transpose
    # the arrows relative to the imshow field.
    n_arrows = min(10, x_sub.size)
    ii = np.unique(np.linspace(0, x_sub.size - 1, n_arrows, dtype=int))
    X_arrow, Y_arrow = np.meshgrid(x_sub[ii], x_sub[ii], indexing="ij")
    qx_arrow = qx[sl, sl][np.ix_(ii, ii)]
    qy_arrow = qy[sl, sl][np.ix_(ii, ii)]
    q_arrow = np.hypot(qx_arrow, qy_arrow)
    q_arrow_safe = np.maximum(q_arrow, 1e-12)
    # Arrow length ~60% of the inter-arrow spacing, in data units, so the
    # arrows stay readable at any N/L while still encoding pure direction.
    spacing = float(x_sub[ii[1]] - x_sub[ii[0]]) if ii.size > 1 else float(dx)
    axs3[2].quiver(
        X_arrow,
        Y_arrow,
        qx_arrow / q_arrow_safe,
        qy_arrow / q_arrow_safe,
        angles="xy",
        scale_units="xy",
        scale=1.0 / (0.6 * spacing),
        pivot="mid",
        color="cyan",
        width=0.004,
        headwidth=3.5,
        headlength=4.0,
        zorder=3,
    )

    axs3[1].tick_params(labelleft=False)
    axs3[2].tick_params(labelleft=False)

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
