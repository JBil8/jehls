import csv

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

# Set publication style
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "font.family": "serif",
        "lines.linewidth": 2,
        "lines.markersize": 8,
    }
)


# Load GMG Benchmark Data
with open("benchmarks/gmg_scaling_benchmark_sjr3.csv", "r") as f:
    next(f)  # Skip header
    gmg_data = [line.strip().split(",") for line in f]

# Extract Converged GMG runs: [N, Time_s, Iterations]
gmg_converged = np.array(
    [[int(row[0]), float(row[2]), int(row[3])] for row in gmg_data if row[1] == "GMG"]
)
# Sort by N
gmg_converged = gmg_converged[gmg_converged[:, 0].argsort()]

N_vals = gmg_converged[:, 0]
times = gmg_converged[:, 1]
iters = gmg_converged[:, 2]

# GPU Data h100
with open("benchmarks/gpu_results_h100.csv", "r") as f:
    next(f)
    gpu_data_h100 = np.array([[int(row[1]), float(row[3])] for row in csv.reader(f)])

# GPU Data b200
with open("benchmarks/gpu_results_b200.csv", "r") as f:
    next(f)
    gpu_data_b200 = np.array([[int(row[1]), float(row[3])] for row in csv.reader(f)])

# CPU Data
with open("benchmarks/cpu_results.csv", "r") as f:
    next(f)
    cpu_data = np.array([[int(row[1]), float(row[3])] for row in csv.reader(f)])


# Group CPU/GPU data to find minimum time per N
def get_best_times(data):
    unique_n = np.unique(data[:, 0])
    return np.array([[n, np.min(data[data[:, 0] == n, 1])] for n in unique_n])


cpu_best = get_best_times(cpu_data)
gpu_best = get_best_times(gpu_data_h100)
gpu_best_b200 = get_best_times(gpu_data_b200)

# Setup figure
fig, axes = plt.subplots(1, 1, figsize=(6, 5))

axes = [axes]
# --- Plot 1: GMG Scaling ---
ax1 = axes[0]
color1 = "#0072B2"
ax1.plot(N_vals, times, marker="o", color=color1, label="GMG Solve Time")

# Explicitly set log-log scales
ax1.set_xscale("log", base=2)
ax1.set_yscale("log")

ax1.set_xlabel("Grid Size (N)")
ax1.set_ylabel("Wall-clock Time (s)", color=color1)
ax1.tick_params(axis="y", labelcolor=color1)

# Theoretical O(N^2) scaling line anchored to the largest grid
scale_factor = times[-1] / (N_vals[-1] ** 2 * np.log(N_vals[-1]))
ax1.plot(
    N_vals,
    scale_factor * (N_vals**2 * np.log(N_vals)),
    "--",
    color="gray",
    label=r"$\mathcal{O}(N^2 \log N)$",
)

ax1.set_ylim(0.005, np.max(times) * 1.3)

# Secondary axis for iterations
ax2 = ax1.twinx()
color2 = "#D55E00"
ax2.plot(N_vals, iters, marker="s", color=color2, linestyle=":")
ax2.set_ylabel("Iterations", color=color2)
ax2.tick_params(axis="y", labelcolor=color2)
ax2.set_ylim(0, np.max(iters) + 5)

ax1.set_title("GMG Preconditioner Scaling")
ax1.grid(True, which="both", ls="--", alpha=0.5)
ax1.set_xticks(N_vals)
ax1.set_xticklabels([str(int(n)) for n in N_vals])

# Merge legends for Plot 1
lines_1, labels_1 = ax1.get_legend_handles_labels()
iter_line = mlines.Line2D(
    [], [], color=color2, marker="s", linestyle=":", label="Iterations"
)
ax1.legend(lines_1 + [iter_line], labels_1 + ["Iterations"], loc="upper left")
plt.tight_layout()
plt.savefig("benchmarks/gmg_scaling_benchmark.png", bbox_inches="tight", dpi=300)
plt.show()

fig, axes = plt.subplots(1, 1, figsize=(6, 5))
axes = [axes]  # Ensure axes is a list for consistent indexing

# --- Plot 2: CPU vs GPU ---
ax3 = axes[0]
ax3.plot(
    gpu_best[:, 0], gpu_best[:, 1], marker="o", label="GPU (H100)", color="#009E73"
)
ax3.plot(
    cpu_best[:, 0],
    cpu_best[:, 1],
    marker="^",
    markersize=10,
    linestyle="--",
    color="#E69F00",
    label="CPU (Best Threads)",
)
ax3.plot(
    gpu_best_b200[:, 0],
    gpu_best_b200[:, 1],
    marker="s",
    markersize=8,
    linestyle=":",
    color="#56B4E9",
    label="GPU (B200)",
)

# Explicitly set log-log scales
ax3.set_xscale("log", base=2)
ax3.set_yscale("log")

ax3.set_xlabel("Grid Size (N)")
ax3.set_ylabel("Wall-clock Time (s)")
ax3.set_title("Hardware Performance: CPU vs GPU")
ax3.grid(True, which="both", ls="--", alpha=0.5)
ax3.set_xticks(gpu_best[:, 0])
ax3.set_xticklabels([str(int(n)) for n in gpu_best[:, 0]])
ax3.legend()

plt.tight_layout()
plt.savefig("benchmarks/cpu_gpu_comparison.png", bbox_inches="tight", dpi=300)
plt.show()
