import glob
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np


def fit_powerlaw(x, y):
    """
    Fits log10(y) = B * log10(x) + log10(A).
    Returns slope (B) and prefactor shift (A).
    """
    if len(x) < 2:
        return 0.0, np.mean(y) if len(y) > 0 else 0.0
    B, logA = np.polyfit(np.log10(x), np.log10(y), 1)
    return B, 10**logA


def main():
    # Update this path to where your sweep results are saved
    base_dir = (
        "/home/jacopo/Documents/phd_research/FSI_project/jax_ehl_3d/results/leidenfrost"
    )

    lambda_lfs = []
    h_centers = []
    h_mins = []
    p_profs = []
    h_profs = []
    x_grids = []

    for folder in glob.glob(os.path.join(base_dir, "run_*")):
        h5_path = os.path.join(folder, "data.h5")
        if not os.path.exists(h5_path):
            continue

        try:
            with h5py.File(h5_path, "r") as f:
                lambda_lf = f.attrs.get("phys_thermal_factor")
                if lambda_lf is None:
                    continue
                lambda_lf = float(lambda_lf)

                lambda_lfs.append(lambda_lf)
                h_centers.append(float(f["h_central"][-1]))
                h_mins.append(float(f["h_minimum"][-1]))

                # Extract centerline pressure profile for the final snapshot
                x_grid = f["x_grid"][:]
                mid = len(x_grid) // 2
                p_profs.append(f["p_snapshots"][-1, :, mid])
                h_profs.append(f["h_snapshots"][-1, :, mid])
                x_grids.append(x_grid)
        except Exception as e:
            print(f"[SKIP] Failed to read {os.path.basename(folder)}: {e}")

    if not lambda_lfs:
        print("[ERROR] No valid data found. Check your base_dir path.")
        return

    # Sort data by lambda_lf
    sort_idx = np.argsort(lambda_lfs)
    lambda_lfs = np.array(lambda_lfs)[sort_idx]
    h_centers = np.array(h_centers)[sort_idx]
    h_mins = np.array(h_mins)[sort_idx]
    p_profs = np.array(p_profs)[sort_idx]
    h_profs = np.array(h_profs)[sort_idx]
    x_grids = np.array(x_grids)[sort_idx]

    # Mask the regimes based on abstract lambda equivalents
    hertz_mask = lambda_lfs <= 1.0
    rigid_mask = lambda_lfs >= 1.0

    # Fit Hertzian Regime
    B_center_hertz, A_center_hertz = fit_powerlaw(
        lambda_lfs[hertz_mask], h_centers[hertz_mask]
    )
    B_min_hertz, A_min_hertz = fit_powerlaw(lambda_lfs[hertz_mask], h_mins[hertz_mask])

    # Fit Rigid Regime
    B_center_rigid, A_center_rigid = fit_powerlaw(
        lambda_lfs[rigid_mask], h_centers[rigid_mask]
    )

    plt.figure(figsize=(4, 4))

    # Raw Data
    plt.loglog(
        lambda_lfs,
        h_centers,
        "o",
        markersize=9,
        color="purple",
        markeredgecolor="black",
        label="$h_{center}$",
    )
    plt.loglog(
        lambda_lfs,
        h_mins,
        "^",
        markersize=9,
        color="orange",
        markeredgecolor="black",
        label="$h_{min}$",
    )

    # Trendlines
    if np.any(hertz_mask):
        x_p_hertz = np.logspace(np.log10(np.min(lambda_lfs)), np.log10(1.0), 50)
        plt.loglog(
            x_p_hertz, A_center_hertz * x_p_hertz**B_center_hertz, "--", color="purple"
        )
        plt.loglog(
            x_p_hertz, A_min_hertz * x_p_hertz**B_min_hertz, "--", color="orange"
        )

    plt.xlim([7e-6, 2])
    plt.ylim([0.02, 2])

    # Annotate fitted slopes
    plt.text(
        0.0001,
        0.15,
        f"$\\Lambda_{{lf}}^{{{B_center_hertz:.2f}}}$",
        color="purple",
        fontsize=12,
    )
    plt.text(
        0.0001,
        0.04,
        f"$\\Lambda_{{lf}}^{{{B_min_hertz:.2f}}}$",
        color="orange",
        fontsize=12,
    )

    plt.xlabel(r"$\Lambda_{lf}$")
    plt.ylabel(r"$h$")
    # plt.title("Leidenfrost Gap Scaling Laws (Abstract Framework)")
    plt.legend(loc="upper left")
    plt.tight_layout()

    out_path = os.path.join(base_dir, "leidenfrost_scaling_laws.png")
    plt.savefig(out_path, dpi=300)
    print(f"[SUCCESS] Plot saved to {out_path}")

    print("\n--- FIT RESULTS ---")
    print(f"Hertzian h_center: slope = {B_center_hertz:.3f} (Theoretical: 0.250)")
    print(f"Hertzian h_min:    slope = {B_min_hertz:.3f} (Theoretical: 0.281)")
    print(f"Rigid h_center:    slope = {B_center_rigid:.3f} (Theoretical: 0.500)")

    # Sort data by lambda_lf
    sort_idx = np.argsort(lambda_lfs)
    lambda_lfs = np.array(lambda_lfs)[sort_idx]
    h_centers = np.array(h_centers)[sort_idx]
    h_mins = np.array(h_mins)[sort_idx]
    p_profs = np.array(p_profs)[sort_idx]
    h_profs = np.array(h_profs)[sort_idx]
    x_grids = np.array(x_grids)[sort_idx]

    # ---------------------------------------------------------
    # Pressure Profile and thickness profile Plot
    # ---------------------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 6.0), sharex=True, layout="constrained")
    # Generate colors based on log(Lambda_LF)
    norm = plt.Normalize(
        vmin=np.log10(np.min(lambda_lfs)), vmax=np.log10(np.max(lambda_lfs))
    )
    cmap = plt.get_cmap("viridis_r")

    for i in range(len(lambda_lfs)):
        color = cmap(norm(np.log10(lambda_lfs[i])))
        ax[0].plot(x_grids[i], p_profs[i], color=color, lw=1.5)
        ax[1].plot(x_grids[i], h_profs[i], color=color, lw=1.5)

    # Overlay analytical Hertzian pressure for reference
    x_p_hertz = np.linspace(-1, 1, 1000)
    p_hertz = np.sqrt(1.0 - x_p_hertz**2)
    ax[0].plot(x_p_hertz, p_hertz, "k--", lw=2.0, label="Hertzian Limit")

    plt.xlim([-2.0, 2.0])
    plt.ylim(bottom=0.0)
    ax[1].set_xlabel(r"$r$")
    ax[0].set_ylabel(r"$p$")
    ax[1].set_ylabel(r"$h$")
    ax[1].set_ylim([0, 2])
    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    # Convert the axes array to a list so it steals space uniformly from the bottom
    cbar = fig.colorbar(
        sm, ax=ax.ravel().tolist(), orientation="horizontal", aspect=40, shrink=0.6
    )
    cbar.set_label(r"$\log_{10}(\Lambda_{LF})$")

    prof_out_path = os.path.join(base_dir, "leidenfrost_pressure_profiles.png")
    plt.savefig(prof_out_path, dpi=300)
    print(f"[SUCCESS] Pressure and thickness profile plot saved to {prof_out_path}")


if __name__ == "__main__":
    main()
