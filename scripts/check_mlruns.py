import sys

import matplotlib.pyplot as plt
import numpy as np


def plot_history(npz_path):
    try:
        data = np.load(npz_path)
    except Exception as e:
        print(f"Failed to load file: {e}")
        sys.exit(1)

    keys = data.files
    num_plots = len(keys)

    fig, axes = plt.subplots(num_plots, 1, figsize=(10, 2.5 * num_plots), sharex=True)
    if num_plots == 1:
        axes = [axes]

    for ax, key in zip(axes, keys, strict=True):
        arr = data[key]
        ax.plot(arr, label=key)
        ax.grid(True)
        ax.legend(loc="upper right")

        # Flag exploding physics
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            ax.set_title(
                f"FAILED: NaN/Inf detected in {key}", color="red", fontweight="bold"
            )
            print(f"Physics exploded in {key}.")

    axes[-1].set_xlabel("Time Step")
    fig.suptitle(f"Simulation History: {npz_path}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_history.py <path_to_npz>")
        sys.exit(1)

    plot_history(sys.argv[1])
