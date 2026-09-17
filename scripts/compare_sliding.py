import os

import matplotlib.pyplot as plt
import numpy as np


def main():

    my_path = "results/steady_sliding/run_85b890/"
    # my_path = "results/steady_sliding/run_07fa23/"

    # Define paths
    wu_p_path = "data_comparison/sliding_wu_pressure.csv"
    wu_h_path = "data_comparison/sliding_wu_deformation.csv"
    my_p_path = os.path.join(my_path, "p_snapshot.csv")
    my_h_path = os.path.join(my_path, "h_snapshot.csv")

    # Load data using NumPy (skipping header row)
    wu_p = np.loadtxt(wu_p_path, delimiter=",", skiprows=1)
    wu_h = np.loadtxt(wu_h_path, delimiter=",", skiprows=1)
    my_p = np.loadtxt(my_p_path, delimiter=",", skiprows=1)
    my_h = np.loadtxt(my_h_path, delimiter=",", skiprows=1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4, 5), sharex=True)

    # Pressure Plot
    ax1.plot(
        wu_p[:, 0],
        wu_p[:, 1],
        linestyle="none",
        marker="o",
        markeredgecolor="red",
        markerfacecolor="none",
        label="Wu et al.",
    )
    ax1.plot(
        my_p[:, 0],
        my_p[:, 1],
        color="black",
        linestyle="-",
        linewidth=2.0,
        label="Solver",
    )
    ax1.set_ylabel("$p$")
    ax1.grid(True)
    ax1.legend(loc="lower center")

    # Film Thickness Plot
    ax2.plot(
        wu_h[:, 0],
        wu_h[:, 1],
        linestyle="none",
        marker="o",
        markeredgecolor="red",
        markerfacecolor="none",
        label="Wu et al.",
    )
    ax2.plot(
        my_h[:, 0],
        my_h[:, 1],
        color="black",
        linestyle="-",
        linewidth=2.0,
        label="Solver",
    )
    ax2.set_xlabel("$x$")
    ax2.set_ylabel("$h$")
    ax2.grid(True)
    # ax2.legend()

    plt.tight_layout()

    plt.savefig(my_path + "comparison_sliding.png", dpi=300)

    plt.show()


if __name__ == "__main__":
    main()
