import os
import sys

import h5py
import jax
import matplotlib.colors as mpcolors
import matplotlib.pyplot as plt
import numpy as np

# Allow running this file directly from any directory
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from config import GridConfig, PatternConfig, PatternType, ShapeConfig, ShapeType
from src.physics.initialization import setup_domain
from src.physics.shapes import compute_dynamic_shape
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
        d_cfg = ShapeConfig()
        p_cfg = PatternConfig()
        a = f.attrs
        grid_cfg = GridConfig(N=len(x), L=float(a.get("grid_L", args.L)))
        shape_cfg = ShapeConfig(
            shape_type=ShapeType(a.get("shape_shape_type", d_cfg.shape_type.value)),
            n=float(a.get("shape_n", d_cfg.n)),
            aspect_ratio=float(a.get("shape_aspect_ratio", d_cfg.aspect_ratio)),
            add_roughness=bool(a.get("shape_add_roughness", d_cfg.add_roughness)),
            roughness_amp=float(a.get("shape_roughness_amp", d_cfg.roughness_amp)),
            A_lobs=float(a.get("shape_A_lobs", d_cfg.A_lobs)),
            n_lobs=int(a.get("shape_n_lobs", d_cfg.n_lobs)),
        )
        pattern_cfg = PatternConfig(
            pattern_enable=bool(a.get("pattern_pattern_enable", p_cfg.pattern_enable)),
            pattern_type=PatternType(
                a.get("pattern_pattern_type", p_cfg.pattern_type.value)
            ),
            pattern_amp=float(a.get("pattern_pattern_amp", p_cfg.pattern_amp)),
            pattern_width=float(a.get("pattern_pattern_width", p_cfg.pattern_width)),
            wavelength=float(a.get("pattern_wavelength", p_cfg.wavelength)),
            start_x=float(a.get("pattern_start_x", p_cfg.start_x)),
            phase_shift=float(a.get("pattern_phase_shift", p_cfg.phase_shift)),
            angle=float(a.get("pattern_angle", p_cfg.angle)),
            n_spiral=int(a.get("pattern_n_spiral", p_cfg.n_spiral)),
            ring_radius=float(a.get("pattern_ring_radius", p_cfg.ring_radius)),
            zernike_radius=float(a.get("pattern_zernike_radius", p_cfg.zernike_radius)),
            zernike_max_amp=float(
                a.get("pattern_zernike_max_amp", p_cfg.zernike_max_amp)
            ),
            zernike_coeffs=tuple(
                float(x) for x in a.get("pattern_zernike_coeffs", p_cfg.zernike_coeffs)
            ),
        )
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
    im1 = axs3[0].imshow(p_plot, extent=extent, origin="lower", cmap="Greys")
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
        cmap="Greys",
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
        cmap="Greys",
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
