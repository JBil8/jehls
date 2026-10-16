import matplotlib.pyplot as plt
import numpy as np


def read_training_data(file_path):
    pattern = (
        r"Step\s+(\d+)\s+\|\s+"
        r"Loss:\s+([-\d.eE]+)\s+\|\s+"
        r"angle:\s+([-\d.eE]+),\s+"
        r"pattern_amp:\s+([-\d.eE]+),\s+"
        r"wavelength:\s+([-\d.eE]+)\s+\|\s+"
        r"Time:\s+([-\d.eE]+)s"
    )

    dtype = [
        ("Step", np.int32),
        ("Loss", np.float64),
        ("angle", np.float64),
        ("pattern_amp", np.float64),
        ("wavelength", np.float64),
        ("Time", np.float64),
    ]

    data = np.fromregex(file_path, pattern, dtype)

    print(f"Read {len(data)} entries from {file_path}")

    return (
        data["Step"],
        data["Loss"],
        data["angle"],
        data["pattern_amp"],
        data["wavelength"],
        data["Time"],
    )


def chevron_pattern(x, y, amp, wave, angle):
    """Reconstructs the chevron geometry from the scalar parameters."""
    k = 2.0 * np.pi / wave
    eps = 0.01
    arg = k * (x * np.cos(angle) + np.sqrt(y**2 + eps**2) * np.sin(angle))
    return amp * (1.0 - np.cos(arg))


def plot_publication_figure(steps, loss, angle, pattern_amp, wavelength):
    fig = plt.figure(figsize=(5, 10))

    gs = fig.add_gridspec(4, 1)
    ax1 = fig.add_subplot(gs[0:2, 0])  # Shape Evolution (Top, Large)
    ax2 = fig.add_subplot(gs[2, 0])  # Loss (Middle, Small)
    ax3 = fig.add_subplot(gs[3, 0], sharex=ax2)  # Parameters (Bottom, Small)

    # --- Panel 1: Top-down Chevron Evolution ---
    x_grid = np.linspace(-1.0, 1.0, 200)
    y_grid = np.linspace(-1.0, 1.0, 200)
    X, Y = np.meshgrid(x_grid, y_grid)

    Z_init = chevron_pattern(X, Y, pattern_amp[0], wavelength[0], angle[0])
    Z_final = chevron_pattern(X, Y, pattern_amp[-1], wavelength[-1], angle[-1])

    # Plot initial state (faded/dashed)
    ax1.contour(
        X,
        Y,
        Z_init,
        levels=[pattern_amp[0]],
        colors="gray",
        alpha=0.9,
        linestyles="dashed",
    )
    # Plot final state (solid red)
    ax1.contour(
        X,
        Y,
        Z_final,
        levels=[pattern_amp[-1]],
        colors="red",
        alpha=0.9,
        linestyles="solid",
    )

    # Legend proxies for ax1
    line_init = plt.Line2D(
        [0], [0], color="gray", linestyle="dashed", alpha=0.5, label="Initial Shape"
    )
    line_final = plt.Line2D(
        [0], [0], color="red", linestyle="solid", alpha=0.9, label="Optimized Shape"
    )
    ax1.legend(handles=[line_init, line_final], loc="upper right", fontsize=13)

    ax1.set_aspect("equal")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$y$")

    # --- Panel 2: Loss Evolution (Middle) ---
    ax2.plot(steps, loss, color="black", linewidth=2.0, label="$F_x$")
    ax2.set_ylabel("$F_x$")
    ax2.grid(True, linestyle="--", alpha=0.5)
    # ax2.legend(loc="upper right")
    plt.setp(ax2.get_xticklabels(), visible=False)

    # --- Panel 3: Parameters Evolution (Bottom) ---
    ax3.plot(steps, angle, color="black", linestyle="--", label="$\\theta$ [rad]")
    ax3.plot(steps, pattern_amp, color="black", linestyle=":", label="$A$")
    ax3.plot(steps, wavelength, color="black", linestyle="-.", label="$\\lambda$")
    ax3.set_xlabel("Optimization Step")
    ax3.set_ylabel("Parameter\nValue")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(
        "scripts/friction_training_evolution_figure.pdf",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()


if __name__ == "__main__":
    path = (
        "/home/jacopo/Documents/phd_research/FSI_project/jax_ehl_3d/"
        "data_comparison/opt_cof_chevron_60_steps_final.out"
    )
    steps, loss, angle, pattern_amp, wavelength, time = read_training_data(path)
    plot_publication_figure(steps, loss, angle, pattern_amp, wavelength)
