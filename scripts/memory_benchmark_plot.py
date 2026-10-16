import argparse

import matplotlib.pyplot as plt
import numpy as np


def read_log(filepath):
    """Parses the 3-case memory sweep output (case | N | Peak VRAM MiB rows)."""
    series = {}
    with open(filepath, "r") as f:
        for line in f:
            if "|" not in line or "Peak VRAM" in line:
                continue
            parts = line.split("|")
            if len(parts) != 3:
                continue
            try:
                case = parts[0].strip()
                N = int(parts[1].strip())
                vram = int(parts[2].strip())
            except ValueError:
                continue  # e.g. "CRASH (Likely OOM)" rows
            N_list, vram_list = series.setdefault(case, ([], []))
            N_list.append(N)
            vram_list.append(vram)
        return {
            case: (np.array(n_list), np.array(v_list) / 1024.0)  # convert to GiB
            for case, (n_list, v_list) in series.items()
        }


def main():
    parser = argparse.ArgumentParser(
        description="Plots peak VRAM scaling from a memory_profile.sh sweep output."
    )
    parser.add_argument("input_file", help="SLURM output of a memory_profile.sh run")
    args = parser.parse_args()

    series = read_log(args.input_file)

    plt.figure(figsize=(4.5, 4))

    styles = {
        "impact_fwd": ("Forward", "o", "teal"),
        # "tribo_pc_fwd": ("Tribology (Load Control + PC)", "s", "purple"),
        "opt_impact": ("Inverse (100 steps)", "^", "darkorange"),
    }
    for case, (label, marker, color) in styles.items():
        if case not in series:
            continue
        N_list, vram_list = series[case]
        plt.plot(
            N_list, vram_list, marker=marker, linestyle="-", color=color, label=label
        )

    # Theoretical O(N^2 log N) reference line, bypassing the static overhead at low N
    if "impact_fwd" in series:
        N_list, vram_list = series["impact_fwd"]
        if len(N_list) > 1:
            N_ref = N_list[3:]  # Start the reference from N=1024
            vram_ref = (
                vram_list[-1]
                * (N_ref / N_list[-1]) ** 2
                * np.log(N_ref)
                / np.log(N_list[-1])
            )
            plt.plot(N_ref, vram_ref, "k--", label="$\\mathcal{O}(N^2 \\log N)$")

    # Formatting
    plt.xscale("log", base=2)
    plt.yscale("log", base=10)
    all_N = sorted({int(n) for N_list, _ in series.values() for n in N_list})
    plt.xticks(
        all_N,
        labels=[str(n) for n in all_N],
        minor=False,
    )

    plt.xlabel("Grid Size (N)")
    plt.ylabel("Peak VRAM (GiB)")
    # plt.title("GPU Memory Consumption Scaling")
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig("benchmarks/memory_scaling.png", dpi=300)


if __name__ == "__main__":
    main()
