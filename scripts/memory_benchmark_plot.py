import matplotlib.pyplot as plt
import numpy as np


def read_log(filepath):
    N_list, vram_list = [], []
    with open(filepath, "r") as f:
        for line in f:
            # Skip headers and empty lines
            if "|" not in line or "Grid" in line:
                continue
            parts = line.split("|")
            if len(parts) == 2:
                N_list.append(int(parts[0].strip()))
                vram_list.append(int(parts[1].strip()))
    return np.array(N_list), np.array(vram_list) / 1024.0  # convrt to GiB


# Ensure these match the actual filenames on your system
file_tribo = "benchmarks/mem_scale_tribo.out"
file_impact = "benchmarks/mem_scale_impact.out"

N_tribo, vram_tribo = read_log(file_tribo)
N_impact, vram_impact = read_log(file_impact)

plt.figure(figsize=(4.5, 4))

plt.plot(
    N_tribo,
    vram_tribo,
    marker="o",
    linestyle="-",
    color="purple",
    label="Tribology (Load Control)",
)
plt.plot(
    N_impact,
    vram_impact,
    marker="s",
    linestyle="-",
    color="teal",
    label="Impact (Inertial)",
)

# Theoretical O(N^2) reference line, bypassing the static overhead at low N
if len(N_impact) > 0:
    N_ref = N_impact[3:]  # Start plotting reference from N=1024
    vram_ref = vram_impact[-1] * (N_ref / N_impact[-1]) ** 2
    plt.plot(N_ref, vram_ref, "k--", label="$\\mathcal{O}(N^2)$")

# Formatting
plt.xscale("log", base=2)
plt.yscale("log", base=10)
plt.xticks(N_tribo, labels=[str(n) for n in N_tribo])

plt.xlabel("Grid Size (N)")
plt.ylabel("Peak VRAM (GiB)")
# plt.title("GPU Memory Consumption Scaling")
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("benchmarks/memory_scaling.png", dpi=300)
