"""Plots the two-lane GMG conditioning benchmark (benchmarks/benchmark_gmg.py).

Figure (2x3): one column per gap state (smooth / deep / rough); top row =
per-lane CG iterations (color = preconditioner, marker = lane: o = p0,
s = pV dashed), bottom row = wall-clock solve time in log scale with the
same preconditioner colors. Non-converged arms (the unconditioned baseline
at large N) are dropped from the plots. Figure 2: hardware comparison from
the benchmark_hardware CSVs (skipped when absent). Figure 3: memory scaling
from a memory_profile.sh sweep log — device peak VRAM (fwd run and
one-process fwd+grad); when the log also contains program-level rows
(mem_ad_impact_fwd/grad sweeps, now retired — see the sweep header), a
second panel plots the XLA temp of the AD extension (skipped when absent;
copy the SLURM mem_scale_<job>.out to benchmarks/mem_scale.out).

Usage: uv run python scripts/compute_benchmark_plots.py [--csv PATH]
    [--out PATH] [--mem-log PATH] [--mem-png PATH]
"""

import argparse
import csv
import os
import re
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

STATE_LABELS = {
    "smooth": "fluid-dominated",
    "deep": "elasticity-dominated (smooth)",
    "rough": "elasticity-dominated (rough)",
}

# Arms with fewer converged grid sizes than this are listed in the console
# summary but not plotted (e.g. the unconditioned baseline only converges
# on the smallest grids).
MIN_POINTS_TO_PLOT = 3

# Memory sweep (benchmarks/memory_profile.sh): cases plotted on the device-
# peak panel, and the VRAM ceiling of the h100 partition (nvidia-smi total).
MEM_CASES = [
    ("impact_fwd", "fwd run (main.py)", "#0072B2", "o", "-"),
    ("opt_impact", "fwd+grad one process (benchmark_opt)", "#D55E00", "s", "--"),
]
H100_VRAM_MIB = 81559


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
    """2x3 layout: columns = gap states, top row = per-lane CG iterations,
    bottom row = wall-clock solve time (log scale, same colors)."""
    preferred = ["smooth", "deep", "rough"]
    found = {st for st, _ in series}
    states = [st for st in preferred if st in found] + sorted(found - set(preferred))

    # Per state: preconditioners with enough converged grid sizes to plot
    plot_series = {}
    for st in states:
        plot_series[st] = {
            p: s
            for (st_, p), s in series.items()
            if st_ == st and len(s["N"]) >= MIN_POINTS_TO_PLOT
        }

    fig, axs = plt.subplots(
        2,
        len(states),
        figsize=(4.2 * len(states), 8.5),
        squeeze=False,
        sharey="row",
        sharex="col",
    )
    n_all = sorted({int(n) for s in series.values() for n in s["N"]})

    for col, st in enumerate(states):
        st_ser = plot_series[st]
        known = ("None", "GMG", "GMG+adaptive", "GMG+har")
        preconds = [p for p in known if p in st_ser] + sorted(set(st_ser) - set(known))

        # --- top: per-lane CG iterations ---------------------------------
        ax = axs[0][col]
        for label in preconds:
            s = st_ser[label]
            color = COLORS.get(label)
            ax.plot(
                s["N"],
                s["iters_p0"],
                marker="o",
                linestyle="-",
                color=color,
                label=f"{label} p0",
            )
            ax.plot(
                s["N"],
                s["iters_pV"],
                marker="s",
                linestyle="--",
                color=color,
                label=f"{label} pV",
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(STATE_LABELS.get(st, st))
        if col == 0:
            ax.set_ylabel("CG iterations")
        ax.set_xticks(n_all)
        ax.set_xticklabels([str(n) for n in n_all], rotation=45)
        ax.grid(True, which="both", ls="--", alpha=0.5)
        if col == 0:
            ax.legend(fontsize=9)

        # --- bottom: wall-clock solve time (log scale) --------------------
        ax = axs[1][col]
        for label in preconds:
            s = st_ser[label]
            ax.plot(
                s["N"],
                s["time"],
                marker="o",
                linestyle="-",
                color=COLORS.get(label),
                label=label,
            )
        gmg = st_ser.get("GMG")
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
        ax.set_ylim([5e-3, 1e2])
        ax.set_xlabel("Grid Size (N)")
        if col == 0:
            ax.set_ylabel("Solve time both lanes (s)")
        ax.set_xticks(n_all)
        ax.set_xticklabels([str(n) for n in n_all], rotation=45)
        ax.grid(True, which="both", ls="--", alpha=0.5)
        if col == 0:
            ax.legend(fontsize=9)

    dropped = {
        (st, p) for (st, p) in series if len(series[(st, p)]["N"]) < MIN_POINTS_TO_PLOT
    }
    if dropped:
        print(f"not plotted (<{MIN_POINTS_TO_PLOT} converged sizes): {sorted(dropped)}")

    # fig.suptitle("Two-lane GMG conditioning: cold INERTIAL split")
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


def load_mem_sweep(path):
    """Parse a memory_profile.sh sweep log (copy of the SLURM mem_scale .out).

    Returns:
      peaks: {(case, n): peak MiB or None for CRASH} from the
        "case | N | Peak VRAM" rows (n is "cs=<chunk>" for calibration rows).
      xla_temp: {(case, n): MiB} first (post-compile) fwd/grad XLA temp row
        after each case row — program-level, no CUDA-context floor.
      cal_lines: chunk-calibration summary lines, verbatim for the console.
    """
    case_re = re.compile(r"^([\w]+) \| (\S+) \| (CRASH.*|\d+)\s*$")
    xla_re = re.compile(
        r"^\s+(?:fwd|grad)\s+\|\s*([\d.]+)\s+\|\s*([\d.]+)\s+\|\s*([\d.]+)"
    )
    peaks, xla_temp, cal_lines = {}, {}, []
    current = None
    with open(path, "r") as f:
        for line in f:
            m = case_re.match(line)
            if m:
                current = (m.group(1), m.group(2))
                peaks[current] = (
                    None if m.group(3).startswith("CRASH") else float(m.group(3))
                )
                continue
            if line.startswith(
                (
                    "chunk calibration",
                    "  C0",
                    "  C1",
                    "  C2",
                    "  optimal chunk",
                    "  NT=",
                )
            ):
                cal_lines.append(line.rstrip())
                continue
            m = xla_re.match(line)
            if m and current is not None:
                xla_temp.setdefault(current, float(m.group(1)))
    return peaks, xla_temp, cal_lines


def plot_memory(mem_log, out_png):
    """Memory scaling from a memory_profile.sh sweep log (skipped if absent).

    Left panel: nvidia-smi peak VRAM vs N for the forward run and the
    one-process fwd+grad run, with the H100 ceiling as a dotted line and OOM
    crashes as red crosses. Right panel: program-level XLA temp of the AD
    benchmark, fwd vs grad — the deterministic buffer assignment without the
    ~640 MiB CUDA-context floor that compresses the device-level ratios.
    """
    if not os.path.exists(mem_log):
        print(f"Skipping memory figure (missing {mem_log})")
        return
    peaks, xla_temp, cal_lines = load_mem_sweep(mem_log)
    crashes = sorted((c, n) for (c, n), p in peaks.items() if p is None)
    if crashes:
        print(f"CRASH rows: {crashes}")
    if cal_lines:
        print("\n".join(cal_lines))

    fwd = {
        int(n): t
        for (c, n), t in xla_temp.items()
        if c == "mem_ad_impact_fwd" and n.isdigit()
    }
    grad = {
        int(n): t
        for (c, n), t in xla_temp.items()
        if c == "mem_ad_impact_grad" and n.isdigit()
    }
    common = sorted(set(fwd) & set(grad))
    if common:
        n_top = common[-1]
        print(f"grad/fwd XLA temp ratio at N={n_top}: {grad[n_top] / fwd[n_top]:.1f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # --- left: device peak VRAM -------------------------------------------
    finite = [p for p in peaks.values() if p is not None]
    top = (
        max(max(finite) * 1.25, H100_VRAM_MIB * 1.12)
        if finite
        else H100_VRAM_MIB * 1.12
    )
    plotted_left = False
    oom_labeled = False
    for case, label, color, marker, ls in MEM_CASES:
        rows = sorted(
            (int(n), p) for (c, n), p in peaks.items() if c == case and n.isdigit()
        )
        if not rows:
            continue
        plotted_left = True
        ok = [(n, p) for n, p in rows if p is not None]
        if ok:
            xs, ys = zip(*ok, strict=True)
            ax1.plot(xs, ys, marker=marker, linestyle=ls, color=color, label=label)
        for n, p in rows:
            if p is None:
                ax1.plot(
                    [n],
                    [top * 0.92],
                    marker="x",
                    linestyle="none",
                    color="red",
                    markersize=10,
                    label=None if oom_labeled else "CRASH (Likely OOM)",
                )
                oom_labeled = True
    if plotted_left:
        ax1.axhline(H100_VRAM_MIB, color="gray", linestyle=":", label="H100 80 GB")
        ax1.set_xscale("log", base=2)
        ax1.set_yscale("log")
        ax1.set_ylim(top=top)
        ax1.set_xlabel("Grid Size (N)")
        ax1.set_ylabel("Peak VRAM (MiB)")
        ax1.set_title("Device peak (nvidia-smi)")
        ns = sorted({int(n) for (c, n) in peaks if n.isdigit()})
        ax1.set_xticks(ns)
        ax1.set_xticklabels([str(n) for n in ns], rotation=45)
        ax1.grid(True, which="both", ls="--", alpha=0.5)
        ax1.legend(fontsize=9)

    # --- right: program-level XLA temp -------------------------------------
    plotted_right = False
    for part, label, color, marker, ls in [
        ("fwd", "fwd (program)", "#0072B2", "o", "-"),
        ("grad", "fwd+grad (program)", "#D55E00", "s", "--"),
    ]:
        rows = sorted(
            (int(n), t)
            for (c, n), t in xla_temp.items()
            if c == f"mem_ad_impact_{part}" and n.isdigit()
        )
        if not rows:
            continue
        plotted_right = True
        xs, ys = zip(*rows, strict=True)
        ax2.plot(xs, ys, marker=marker, linestyle=ls, color=color, label=label)
    if plotted_right:
        ax2.set_xscale("log", base=2)
        ax2.set_yscale("log")
        ax2.set_xlabel("Grid Size (N)")
        ax2.set_ylabel("XLA temp (MiB)")
        ax2.set_title("Program-level buffer assignment")
        ns = sorted({int(n) for (c, n) in xla_temp if n.isdigit()})
        ax2.set_xticks(ns)
        ax2.set_xticklabels([str(n) for n in ns], rotation=45)
        ax2.grid(True, which="both", ls="--", alpha=0.5)
        ax2.legend(fontsize=9)

    if not (plotted_left or plotted_right):
        print(f"No plottable memory rows in {mem_log}; skipping memory figure.")
        plt.close(fig)
        return

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    print(f"Saved {out_png}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=str,
        default="benchmarks/gmg_scaling_benchmark_haar_rough_b200.csv",
    )
    parser.add_argument(
        "--out", type=str, default="benchmarks/gmg_three_state_scaling.png"
    )
    parser.add_argument(
        "--mem-log",
        type=str,
        default="benchmarks/mem_scale.out",
        help="memory_profile.sh sweep log (copy of the SLURM mem_scale .out)",
    )
    parser.add_argument("--mem-png", type=str, default="benchmarks/memory_scaling.png")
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
    plot_gmg(series, args.out)
    plot_hardware("benchmarks/cpu_gpu_comparison.png")
    plot_memory(args.mem_log, args.mem_png)


if __name__ == "__main__":
    main()
