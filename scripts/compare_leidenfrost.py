"""Compare leidenfrost sweep runs: gap scaling laws + pressure/thickness profiles.

Runs are collected from ``<base_dir>/run_*/data.h5`` and selected per campaign:
runs are filtered to a common grid size (``--N``) and deduplicated on
``lambda_lf`` (``phys_thermal_factor``), keeping the newest ``data.h5`` per
value unless ``--keep_all`` is passed — stale duplicates from earlier campaigns
silently bias the power-law fits otherwise.

Usage:
    uv run python scripts/compare_leidenfrost.py [--base_dir DIR] [--N 1024]
                                                 [--keep_all]
"""

import argparse
import glob
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_BASE_DIR = (
    "/home/jacopo/Documents/phd_research/FSI_project/jax_ehl_3d/results/leidenfrost"
)


def fit_powerlaw(x, y):
    """
    Fits log10(y) = B * log10(x) + log10(A).
    Returns slope (B) and prefactor shift (A).
    """
    if len(x) < 2:
        return 0.0, np.mean(y) if len(y) > 0 else 0.0
    B, logA = np.polyfit(np.log10(x), np.log10(y), 1)
    return B, 10**logA


def load_records(base_dir: str, n_grid: int) -> list[dict]:
    """Collects one record per readable run with a matching grid size."""
    records = []
    for folder in sorted(glob.glob(os.path.join(base_dir, "run_*"))):
        h5_path = os.path.join(folder, "data.h5")
        if not os.path.exists(h5_path):
            continue

        name = os.path.basename(folder)
        try:
            with h5py.File(h5_path, "r") as f:
                lam = f.attrs.get("phys_thermal_factor")
                if lam is None:
                    print(f"[SKIP] {name}: no phys_thermal_factor attribute")
                    continue

                x_grid = f["x_grid"][:]
                if len(x_grid) != n_grid:
                    print(f"[SKIP] {name}: grid N={len(x_grid)} != {n_grid}")
                    continue

                mid = len(x_grid) // 2
                records.append(
                    {
                        "folder": name,
                        "mtime": os.path.getmtime(h5_path),
                        "lam": float(lam),
                        "h_center": float(f["h_central"][-1]),
                        "h_min": float(f["h_minimum"][-1]),
                        "p_prof": f["p_snapshots"][-1, :, mid],
                        "h_prof": f["h_snapshots"][-1, :, mid],
                        "x_grid": x_grid,
                        "n_snap": f["p_snapshots"].shape[0],
                    }
                )
        except Exception as e:
            print(f"[SKIP] Failed to read {name}: {e}")
    return records


def dedupe_by_lambda(
    records: list[dict], keep_all: bool
) -> tuple[list[dict], list[dict]]:
    """Keeps the newest data.h5 per lambda value; --keep_all disables it."""
    if keep_all:
        return records, []
    best: dict[float, dict] = {}
    for rec in sorted(records, key=lambda r: r["mtime"], reverse=True):
        best.setdefault(round(rec["lam"], 12), rec)
    kept = list(best.values())
    kept_ids = {id(rec) for rec in kept}
    dropped = [rec for rec in records if id(rec) not in kept_ids]
    return kept, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_dir", type=str, default=DEFAULT_BASE_DIR)
    parser.add_argument(
        "--N", type=int, default=1024, help="Common grid size filter (x_grid length)"
    )
    parser.add_argument(
        "--keep_all",
        action="store_true",
        help="Disable deduplication of repeated lambda_lf values",
    )
    args = parser.parse_args()

    records = load_records(args.base_dir, args.N)
    kept, dropped = dedupe_by_lambda(records, args.keep_all)

    if not kept:
        print("[ERROR] No valid data found. Check your base_dir path.")
        return

    print(f"\n--- Kept runs ({len(kept)}) ---")
    for rec in sorted(kept, key=lambda r: r["lam"]):
        print(
            f"  {rec['folder']}: lambda_lf={rec['lam']:.3g}  "
            f"N={len(rec['x_grid'])}  n_snap={rec['n_snap']}"
        )
    if dropped:
        print(f"--- Dropped runs ({len(dropped)}) ---")
        for rec in sorted(dropped, key=lambda r: r["lam"]):
            print(
                f"  {rec['folder']}: lambda_lf={rec['lam']:.3g}  "
                f"(duplicate lambda, older data.h5)"
            )

    # Sort data by lambda_lf (scalars as dense arrays; profiles as lists —
    # runs may differ in metadata and the profile plot indexes them per run)
    sort_idx = np.argsort([rec["lam"] for rec in kept])
    lambda_lfs = np.array([kept[i]["lam"] for i in sort_idx])
    h_centers = np.array([kept[i]["h_center"] for i in sort_idx])
    h_mins = np.array([kept[i]["h_min"] for i in sort_idx])
    p_profs = [kept[i]["p_prof"] for i in sort_idx]
    h_profs = [kept[i]["h_prof"] for i in sort_idx]
    x_grids = [kept[i]["x_grid"] for i in sort_idx]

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

    out_path = os.path.join(args.base_dir, "leidenfrost_scaling_laws.png")
    plt.savefig(out_path, dpi=300)
    print(f"[SUCCESS] Plot saved to {out_path}")

    print("\n--- FIT RESULTS ---")
    print(f"Hertzian h_center: slope = {B_center_hertz:.3f} (Theoretical: 0.250)")
    print(f"Hertzian h_min:    slope = {B_min_hertz:.3f} (Theoretical: 0.281)")
    print(f"Rigid h_center:    slope = {B_center_rigid:.3f} (Theoretical: 0.500)")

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

    prof_out_path = os.path.join(args.base_dir, "leidenfrost_pressure_profiles.png")
    plt.savefig(prof_out_path, dpi=300)
    print(f"[SUCCESS] Pressure and thickness profile plot saved to {prof_out_path}")


if __name__ == "__main__":
    main()
