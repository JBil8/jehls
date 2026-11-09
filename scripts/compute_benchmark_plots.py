"""Plots the two-lane GMG conditioning benchmark (benchmarks/benchmark_gmg.py).

Figure 1 (2x2): solve time and per-lane CG iterations vs N for the smooth
(fluid-dominated) and deep (elasticity-dominated) state arms, with the
adaptive-elastic-weight variant on the deep arm. Figure 2: hardware
comparison from the benchmark_hardware CSVs (skipped when absent).

Usage: uv run python scripts/compute_benchmark_plots.py [--csv PATH]
"""

import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set publication style
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 10,
        "font.family": "serif",
        "lines.linewidth": 2,
        "lines.markersize": 8,
    }
)

COLORS = {
    "None": "#7F7F7F",
    "GMG": "#0072B2",
    "GMG+adaptive": "#D55E00",
    "GMG+haar": "#009E73",
}


def load_gmg_csv(path):
    """Rows -> {(state, precond): dict of sorted arrays} over converged runs."""
    with open(path, "r") as f:
        rows = list(csv.DictReader(f))

    series = {}
    for row in rows:
        if row["Converged"].strip() != "True":
            continue
        key = (row["State"], row["Preconditioner"])
        series.setdefault(key, {"N": [], "time": [], "iters_p0": [], "iters_pV": []})
        s = series[key]
        s["N"].append(int(row["N"]))
        s["time"].append(float(row["Avg_Time_s"]))
        s["iters_p0"].append(int(row["Iters_p0"]))
        s["iters_pV"].append(int(row["Iters_pV"]))

    for s in series.values():
        order = np.argsort(s["N"])
        for k in s:
            s[k] = np.asarray(s[k])[order]
    return series


def plot_gmg(series, out_png):
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))

    def state_series(state):
        return {p: s for (st, p), s in series.items() if st == state}

    # (0,0) smooth: solve time vs N
    ax = axs[0, 0]
    for label, s in state_series("smooth").items():
        ax.plot(s["N"], s["time"], marker="o", color=COLORS.get(label), label=label)
    gmg = state_series("smooth").get("GMG")
    if gmg is not None:
        n, t = gmg["N"], gmg["time"]
        scale = t[-1] / (n[-1] ** 2 * np.log(n[-1]))
        ax.plot(
            n,
            scale * n**2 * np.log(n),
            "--",
            color="gray",
            alpha=0.7,
            label=r"$\mathcal{O}(N^2 \log N)$",
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("Smooth state (fluid-dominated)")
    ax.set_ylabel("Solve time both lanes (s)")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend()

    # (0,1) smooth: per-lane iterations
    ax = axs[0, 1]
    for label, s in state_series("smooth").items():
        if label == "None":
            continue
        ax.plot(
            s["N"],
            s["iters_p0"],
            marker="o",
            color=COLORS.get(label),
            label=f"{label} p0",
        )
        ax.plot(
            s["N"],
            s["iters_pV"],
            marker="s",
            linestyle="--",
            color=COLORS.get(label),
            label=f"{label} pV",
        )
    ax.set_xscale("log", base=2)
    ax.set_title("Smooth state")
    ax.set_ylabel("CG iterations")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend()

    # (1,0) deep: solve time vs N
    ax = axs[1, 0]
    for label, s in state_series("deep").items():
        ax.plot(s["N"], s["time"], marker="o", color=COLORS.get(label), label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("Deep state (elasticity-dominated)")
    ax.set_xlabel("Grid Size (N)")
    ax.set_ylabel("Solve time both lanes (s)")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend()

    # (1,1) deep: per-lane iterations, GMG vs adaptive
    ax = axs[1, 1]
    for label, s in state_series("deep").items():
        if label == "None":
            continue
        ax.plot(
            s["N"],
            s["iters_p0"],
            marker="o",
            color=COLORS.get(label),
            label=f"{label} p0",
        )
        ax.plot(
            s["N"],
            s["iters_pV"],
            marker="s",
            linestyle="--",
            color=COLORS.get(label),
            label=f"{label} pV",
        )
    ax.set_xscale("log", base=2)
    ax.set_title("Deep state")
    ax.set_xlabel("Grid Size (N)")
    ax.set_ylabel("CG iterations")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend()

    fig.suptitle("Two-lane GMG conditioning: cold INERTIAL split")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    print(f"Saved {out_png}")


def plot_hardware(out_png):
    """CPU vs GPU scaling from the benchmark_hardware CSVs (best time per N)."""

    def load_best(path):
        if not os.path.exists(path):
            print(f"Skipping hardware series (missing {path})")
            return None
        with open(path, "r") as f:
            next(f)
            data = np.array([[int(row[1]), float(row[3])] for row in csv.reader(f)])
        unique_n = np.unique(data[:, 0])
        return np.array([[n, np.min(data[data[:, 0] == n, 1])] for n in unique_n])

    series = [
        (
            "GPU (H100)",
            "#009E73",
            "o",
            "-",
            load_best("benchmarks/gpu_results_h100.csv"),
        ),
        (
            "GPU (B200)",
            "#56B4E9",
            "s",
            ":",
            load_best("benchmarks/gpu_results_b200.csv"),
        ),
        (
            "CPU (best threads)",
            "#E69F00",
            "^",
            "--",
            load_best("benchmarks/cpu_results.csv"),
        ),
    ]
    series = [(lab, c, m, ls, d) for lab, c, m, ls, d in series if d is not None]
    if not series:
        print("No hardware CSVs found; skipping hardware figure.")
        return

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    for label, color, marker, linestyle, d in series:
        ax.plot(
            d[:, 0],
            d[:, 1],
            marker=marker,
            linestyle=linestyle,
            label=label,
            color=color,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Grid Size (N)")
    ax.set_ylabel("Wall-clock Time (s)")
    ax.set_title("Hardware Performance: CPU vs GPU")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.set_xticks(series[0][4][:, 0])
    ax.set_xticklabels([str(int(n)) for n in series[0][4][:, 0]])
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    print(f"Saved {out_png}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=str, default="benchmarks/gmg_scaling_benchmark.csv"
    )
    args = parser.parse_args()

    series = load_gmg_csv(args.csv)
    if not series:
        print(f"No converged rows found in {args.csv}")
        return
    for (state, precond), s in sorted(series.items()):
        print(
            f"{state:<7} {precond:<13} N=[{s['N'][0]}..{s['N'][-1]}] "
            f"p0 {s['iters_p0'][0]}->{s['iters_p0'][-1]}, "
            f"pV {s['iters_pV'][0]}->{s['iters_pV'][-1]}"
        )
    plot_gmg(series, "benchmarks/gmg_two_lane_scaling.png")
    plot_hardware("benchmarks/cpu_gpu_comparison.png")


if __name__ == "__main__":
    main()
