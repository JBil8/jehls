import glob
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np


def load_digitized_data(csv_path):
    if not os.path.exists(csv_path):
        print(f"[WARNING] Digitized CSV file not found: {csv_path}")
        return None, None
    try:
        data = np.loadtxt(csv_path, delimiter=",")
        if data.ndim != 2 or data.shape[1] < 2:
            return None, None
        t, val = data[:, 0], data[:, 1]
        sort_indices = np.argsort(t)
        return t[sort_indices], val[sort_indices]
    except Exception as e:
        print(f"[ERROR] Failed reading {csv_path}: {e}")
        return None, None


def main():
    # Adjust paths based on where you run the script
    base_dir = (
        "/home/jacopo/Documents/phd_research/FSI_project/jax_ehl_3d/results/adhesion"
    )
    digitized_dir = (
        "/home/jacopo/Documents/phd_research/FSI_project/jax_ehl_3d/data_comparison"
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12), sharex=True)
    fig.suptitle("Adhesion Comparison (JAX 3D vs Bertin)")

    # 1. Define the 4 target regimes
    expected_ratios = {
        0.1: {"suffix": "0.1", "color": "gray"},
        1.0: {"suffix": "1", "color": "blue"},
        10.0: {"suffix": "10", "color": "orange"},
        100.0: {"suffix": "100", "color": "red"},
    }

    # 2. Unconditionally load and plot all digitized Bertin data
    for _, config in expected_ratios.items():
        s = config["suffix"]
        c = config["color"]

        f_csv = os.path.join(digitized_dir, f"f_adhesion_{s}.csv")
        w_csv = os.path.join(digitized_dir, f"w_adhesion_{s}.csv")

        t_w, w_dig = load_digitized_data(w_csv)
        t_f, f_dig = load_digitized_data(f_csv)

        if t_w is not None:
            ax1.plot(
                t_w,
                w_dig,
                color=c,
                linestyle="--",
                alpha=0.6,
                label=f"Asym (h*/\u03b4_0={s})",
            )
        if t_f is not None:
            ax2.plot(
                t_f,
                f_dig,
                color=c,
                linestyle="--",
                alpha=0.6,
                label=f"Asym (h*/\u03b4_0={s})",
            )

    # 3. Scan for existing JAX 3D simulations and overlay them
    run_folders = glob.glob(os.path.join(base_dir, "run_*"))
    for folder in run_folders:
        h5_path = os.path.join(folder, "data.h5")
        if not os.path.exists(h5_path):
            continue

        with h5py.File(h5_path, "r") as f:
            # Check scenario
            scenario = f.attrs.get("scenario", b"")
            if isinstance(scenario, bytes):
                scenario = scenario.decode("utf-8")
            if scenario and scenario != "adhesion":
                continue

            # Check initial gap
            delta_0 = f.attrs.get("sim_initial_gap")
            if delta_0 is None:
                delta_0 = f.attrs.get("initial_gap")
            if delta_0 is None:
                continue

            # Match initial_gap to ratio (since h* = 1.0, ratio = 1 / delta_0)
            sim_ratio = None
            for ratio in expected_ratios.keys():
                if np.isclose(delta_0, 1.0 / ratio):
                    sim_ratio = ratio
                    break

            if sim_ratio is None:
                continue

            c = expected_ratios[sim_ratio]["color"]
            s = expected_ratios[sim_ratio]["suffix"]

            try:
                t_sim = f["time"][:]
                force_sim = f["Force"][:]
                w_sim = f["D"][:] - f["h_central"][:]
            except KeyError:
                continue

        # Plot matching JAX 3D data
        ax1.plot(
            t_sim, w_sim, color=c, linestyle="-", label=f"JAX 3D (h*/\u03b4_0={s})"
        )
        ax2.plot(
            t_sim,
            force_sim,
            color=c,
            linestyle="-",
            label=f"JAX 3D (h*/\u03b4_0={s})",
        )

    # 4. Formatting and Legend Deduplication
    def deduplicate_legend(ax):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles, strict=True))
        # Sort so JAX 3D appears before Bertin in the legend block
        sorted_labels = sorted(by_label.keys(), key=lambda x: ("Bertin" in x, x))
        ax.legend(
            [by_label[k] for k in sorted_labels],
            sorted_labels,
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
        )

    ax1.set_xlabel("Time t / (h*/V)")
    ax1.set_ylabel("Central Deformation w / h*")
    ax1.grid(True)
    deduplicate_legend(ax1)

    ax2.set_xlabel("Time t / (h*/V)")
    ax2.set_ylabel("Adhesive Force F / F*")
    ax2.grid(True)
    ax2.set_xlim([0, 10])
    deduplicate_legend(ax2)

    plt.tight_layout()
    output_path = os.path.join(base_dir, "combined_adhesion_comparison.png")
    plt.savefig(output_path)
    plt.close()

    print(f"[SUCCESS] Saved combined plot to {output_path}")


if __name__ == "__main__":
    main()
