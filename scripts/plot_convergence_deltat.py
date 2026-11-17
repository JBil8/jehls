import glob
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np


def compute_temporal_convergence(base_dir="results"):
    # Sweep layout: {base_dir}/dt_<DT>/impact/run_<hash>/data.h5 (one base_dir
    # per dt in the sweep generator). The dt_* scoping keeps identically-hashed
    # runs from other studies (e.g. the N=512/dt=0.0005 point of the dx sweep)
    # out of the fit.
    h5_files = glob.glob(os.path.join(base_dir, "dt_*", "impact", "run_*", "data.h5"))

    if not h5_files:
        print(f"Error: No data.h5 files found in {base_dir}/dt_*/impact/run_*")
        return

    # 1. Reconstruct the exact sweep logic
    T_INI = 0.1
    T_MAIN = 2.0
    NUM_CHUNKS = 20
    N_GRID = 512
    expected_dts = [0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001]

    valid_configs = {}
    for exp_dt in expected_dts:
        # int(round(...)) replicates the bash awk 'printf "%.0f"' behavior
        nt_ini = int(round(T_INI / exp_dt))
        nt_total = int(round(T_MAIN / exp_dt))
        chunk_size = nt_total // NUM_CHUNKS
        valid_configs[exp_dt] = {
            "N": N_GRID,
            "NT_ini": nt_ini,
            "NT_total": nt_total,
            "chunk_size": chunk_size,
        }

    runs = []

    # 2. Filter files
    for fpath in h5_files:
        with h5py.File(fpath, "r") as f:
            # Safely extract attributes (handling potential prefixing variations)
            dt = f.attrs.get("dt", f.attrs.get("sim_dt"))
            N = f.attrs.get("N", f.attrs.get("grid_N"))
            nt_ini = f.attrs.get("NT_ini", f.attrs.get("sim_NT_ini"))
            nt_total = f.attrs.get("NT_total", f.attrs.get("sim_NT_total"))
            chunk = f.attrs.get("chunk_size", f.attrs.get("sim_chunk_size"))

            if dt is None or N is None:
                continue

            # Identify if the file's dt belongs to our sweep
            matched_dt = None
            for exp_dt in expected_dts:
                if np.isclose(dt, exp_dt, rtol=1e-5):
                    matched_dt = exp_dt
                    break

            if matched_dt is None:
                continue

            # Verify the integer parameters match the sweep precisely
            cfg = valid_configs[matched_dt]
            if (
                N == cfg["N"]
                and nt_ini == cfg["NT_ini"]
                and nt_total == cfg["NT_total"]
                and chunk == cfg["chunk_size"]
            ):
                runs.append(
                    {
                        "dt": matched_dt,
                        "p": f["p_snapshots"][-1][:],
                        "h": f["h_snapshots"][-1][:],
                    }
                )

    if len(runs) < 2:
        print(
            "Error: Found fewer than 2 valid runs matching the sweep logic. "
            "Cannot compute convergence."
        )
        return

    print(f"Successfully loaded {len(runs)} valid runs from the sweep.")

    # 3. Sort and compute errors
    runs.sort(key=lambda x: x["dt"], reverse=True)
    ref_run = runs[-1]
    ref_p = ref_run["p"]
    ref_h = ref_run["h"]

    print(f"Using dt={ref_run['dt']} as the reference solution.")

    dt_vals = []
    e_p = []
    e_h = []

    for run in runs[:-1]:
        dt_vals.append(run["dt"])
        e_p.append(np.sqrt(np.mean((run["p"] - ref_p) ** 2)))
        e_h.append(np.sqrt(np.mean((run["h"] - ref_h) ** 2)))

    dt_vals = np.array(dt_vals)
    e_p = np.array(e_p)
    e_h = np.array(e_h)

    order_p, _ = np.polyfit(np.log(dt_vals), np.log(e_p), 1)
    order_h, _ = np.polyfit(np.log(dt_vals), np.log(e_h), 1)

    print(f"Pressure Convergence Order: {order_p:.2f}")
    print(f"Thickness Convergence Order: {order_h:.2f}")

    # 4. Plot
    plt.figure(figsize=(4.5, 4), dpi=300)
    plt.loglog(
        dt_vals,
        e_p,
        "k-o",
        linewidth=2,
        markersize=8,
        label=f"$e_p \\approx \\Delta t^{{{order_p:.2f}}}$",
    )
    plt.loglog(
        dt_vals,
        e_h,
        "b-o",
        linewidth=2,
        markersize=8,
        label=f"$e_h \\approx \\Delta t^{{{order_h:.2f}}}$",
    )

    plt.xlabel("$\\Delta t$")
    plt.ylabel("$L_2$ Error")
    # plt.title("Temporal Convergence")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=12)
    plt.tight_layout()

    save_path = os.path.join(base_dir, "temporal_convergence.png")
    plt.savefig(save_path)
    print(f"Plot saved to {save_path}")


if __name__ == "__main__":
    compute_temporal_convergence()
