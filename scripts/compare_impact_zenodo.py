import glob
import os

import h5py
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

# Set publication style
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "font.family": "serif",
        "lines.linewidth": 2.0,
    }
)


def main():
    ref_file = "data_comparison/zenodo_axisymmetric.h5"
    res_dir = "results/impact/comparison_axis_3d"

    target_cases = [(100.0, 2.0), (1000.0, 2.0), (100.0, 4.0), (1000.0, 4.0)]

    # 4 distinct colors for the 4 physical cases
    case_colors = {
        (100.0, 2.0): "#1f77b4",  # Blue
        (1000.0, 2.0): "#2ca02c",  # Green
        (100.0, 4.0): "#ff7f0e",  # Orange
        (1000.0, 4.0): "#d62728",  # Red
    }

    # Setup Figures
    fig_mac, axs_mac = plt.subplots(2, 2, figsize=(6.5, 6), sharex=True)
    ax_D, ax_V = axs_mac[0, 0], axs_mac[0, 1]
    ax_F, ax_hc = axs_mac[1, 0], axs_mac[1, 1]

    fig_prof, (ax_h, ax_p) = plt.subplots(1, 2, figsize=(6.5, 3), sharex=True)

    # ---------------- Load Solver Data (3D) ----------------
    h5_files = glob.glob(os.path.join(res_dir, "**", "data.h5"), recursive=True)
    latest_files = {}
    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as f:
            st = float(f.attrs.get("phys_stokes", -1))
            n = float(f.attrs.get("shape_n", -1))
            if (st, n) in target_cases:
                mtime = os.path.getmtime(h5_path)
                if (st, n) not in latest_files or mtime > latest_files[(st, n)][0]:
                    latest_files[(st, n)] = (mtime, h5_path)

    for _, h5_path in latest_files.values():
        with h5py.File(h5_path, "r") as f:
            st = float(f.attrs.get("phys_stokes", -1))
            n = float(f.attrs.get("shape_n", -1))

            c = case_colors[(st, n)]

            t = f["time"][:]
            D = f["D"][:]
            V = f["V"][:]
            F_val = f["Force"][:] / np.pi * 2.0
            hc = f["h_central"][:]

            # Macroscopic Plots (Solid line)
            ax_D.plot(t, D, color=c, ls="-", lw=1.8)
            ax_V.plot(t, V, color=c, ls="-", lw=1.8)
            ax_F.plot(t, F_val, color=c, ls="-", lw=1.8)
            ax_hc.plot(t, hc, color=c, ls="-", lw=1.8)

            # Profile at Max Indentation
            idx_max = np.argmin(D)
            h_snaps = f["h_snapshots"]
            p_snaps = f["p_snapshots"]
            N_grids = h_snaps.shape[0]
            grid_idx = min(int((idx_max / max(1, len(t))) * N_grids), N_grids - 1)

            x_grid = f["x_grid"][:]
            mid = len(x_grid) // 2
            h_prof = h_snaps[grid_idx, :, mid]
            p_prof = p_snaps[grid_idx, :, mid]

            ax_h.plot(x_grid, h_prof, color=c, ls="-", lw=1.8)
            ax_p.plot(x_grid, p_prof, color=c, ls="-", lw=1.8)

        # ---------------- Load Reference Data (Axisymmetric) ----------------
        if os.path.exists(ref_file):
            with h5py.File(ref_file, "r") as ref:
                r = ref["r_grid"][:]
                r_mir = (
                    np.concatenate([-r[::-1], r[1:]])
                    if r[0] == 0
                    else np.concatenate([-r[::-1], r])
                )

                time_grid = ref["time_grid"][:]
                snap_idx = ref["snapshot_indices"][:]
                t_snaps = time_grid[snap_idx]

                for st, n in target_cases:
                    grp_name = f"Stokes_{st:.1f}/Shape_{n:.1f}"
                    if grp_name not in ref:
                        continue

                    grp = ref[grp_name]
                    D = grp["D_snapshots"][:]
                    V = grp["V"][:]
                    F = grp["Force"][:]  # Scale to 3D total force
                    hc = grp["Central_h"][:]

                    # Dynamic alignment to D_0 = 1.0
                    time_shift = (1.0 - D[0]) / abs(V[0]) if abs(V[0]) > 0 else 0.0

                    c = case_colors[(st, n)]

                    # Macroscopic Plots (Dotted, thicker)
                    ax_D.plot(t_snaps + time_shift, D, color=c, ls=":", lw=3.0)
                    ax_V.plot(t_snaps + time_shift, V, color=c, ls=":", lw=3.0)
                    ax_F.plot(t_snaps + time_shift, F, color=c, ls=":", lw=3.0)
                    ax_hc.plot(t_snaps + time_shift, hc, color=c, ls=":", lw=3.0)

                    # Profiles at Max Indentation
                    idx_max = np.argmin(D)
                    w_max = grp["w_snapshots"][idx_max]
                    p_max = grp["p_snapshots"][idx_max]
                    D_max = D[idx_max]

                    h_max = D_max + 0.5 * r**n - w_max
                    h_mir = (
                        np.concatenate([h_max[::-1], h_max[1:]])
                        if r[0] == 0
                        else np.concatenate([h_max[::-1], h_max])
                    )
                    p_mir = (
                        np.concatenate([p_max[::-1], p_max[1:]])
                        if r[0] == 0
                        else np.concatenate([p_max[::-1], p_max])
                    )

                    ax_h.plot(r_mir, h_mir, color=c, ls=":", lw=3.0)
                    ax_p.plot(r_mir, p_mir, color=c, ls=":", lw=3.0)

    # ---------------- Legend Construction ----------------
    case_handles = [
        mlines.Line2D(
            [],
            [],
            color=case_colors[(st, n)],
            lw=2.2,
            label=f"St={int(st)}, n={int(n)}",
        )
        for (st, n) in target_cases
    ]
    method_handles = [
        mlines.Line2D([], [], color="black", lw=1.8, ls="-", label="3D Solver"),
        mlines.Line2D([], [], color="black", lw=2.8, ls=":", label="Axisym Ref"),
    ]

    # ---------------- 4. Formatting Macroscopic ----------------
    ax_D.set_ylabel("$D$")
    ax_V.set_ylabel("$V$")
    ax_F.set_ylabel("$F_z$")
    ax_hc.set_ylabel("$h_c$")
    ax_F.set_xlabel("$t$")
    ax_hc.set_xlabel("$t$")

    for ax in axs_mac.flat:
        ax.grid(True, linestyle="--", alpha=0.4)

    # Attach two neat legends on top row subplots
    ax_D.legend(
        handles=case_handles, loc="upper center", framealpha=0.9, title="Physical Cases"
    )
    ax_V.legend(
        handles=method_handles, loc="lower right", framealpha=0.9, title="Method"
    )

    fig_mac.tight_layout()
    fig_mac.savefig("scripts/validation_macroscopic.png", dpi=300, bbox_inches="tight")

    # ---------------- 5. Formatting Profiles ----------------
    ax_h.set_ylim([0, 1.0])
    ax_h.set_title("Film Thickness Profile", fontweight="bold")
    ax_h.set_xlabel("$x, r$")
    ax_h.set_ylabel("$h$")
    ax_h.set_xlim(-1.5, 1.5)
    ax_h.grid(True, linestyle="--", alpha=0.4)

    ax_p.set_title("Pressure Profile", fontweight="bold")
    ax_p.set_xlabel("$x, r$")
    ax_p.set_ylabel("$p$")
    ax_p.set_xlim(-1.5, 1.5)
    ax_p.grid(True, linestyle="--", alpha=0.4)

    # Shared bottom legend for profiles
    # fig_prof.legend(
    #     handles=case_handles + method_handles,
    #     loc="lower center",
    #     bbox_to_anchor=(0.5, -0.05),
    #     ncol=6,
    #     frameon=True,
    # )

    fig_prof.tight_layout()
    fig_prof.subplots_adjust(bottom=0.20)
    fig_prof.savefig("scripts/validation_profiles.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
