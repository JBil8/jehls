import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable


def read_training_data(file_path):
    pattern = (
        r"Step\s+(\d+)\s+\|\s+"
        r"Loss:\s+([-\d.eE]+)\s+\|\s+"
        r"pattern_amp:\s+([-\d.eE]+),\s+"
        r"pattern_width:\s+([-\d.eE]+),\s+"
        r"ring_radius:\s+([-\d.eE]+)\s+\|\s+"
        r"Time:\s+([-\d.eE]+)s"
    )

    dtype = [
        ("Step", np.int32),
        ("Loss", np.float64),
        ("pattern_amp", np.float64),
        ("pattern_width", np.float64),
        ("ring_radius", np.float64),
        ("Time", np.float64),
    ]

    data = np.fromregex(file_path, pattern, dtype)

    return (
        data["Step"],
        data["Loss"],
        data["pattern_amp"],
        data["pattern_width"],
        data["ring_radius"],
        data["Time"],
    )


def plot_publication_figure(steps, loss, pattern_amp, pattern_width, ring_radius):
    # Increased height to accommodate vertical stacking without squashing subplots
    fig = plt.figure(figsize=(5, 10))

    # Custom layout: 1 column, 4 rows. Top plot gets 2 rows, bottom plots get 1 each.
    gs = fig.add_gridspec(4, 1)
    ax1 = fig.add_subplot(gs[0:2, 0])  # Shape Evolution (Top, Large)
    ax2 = fig.add_subplot(gs[2, 0])  # Loss (Middle, Small)
    ax3 = fig.add_subplot(gs[3, 0], sharex=ax2)  # Parameters (Bottom, Small)

    # --- Panel 1: Shape Evolution ---
    x = np.linspace(0, 1.1, 1000)
    base_shape = 0.5 * x**2
    skip_steps = 5

    # Crop the colormap to avoid pure white and pure black
    cmap_base = plt.get_cmap("Greys")
    cmap_cropped = mcolors.LinearSegmentedColormap.from_list(
        "trunc_Greys", cmap_base(np.linspace(0.3, 0.8, 256))
    )
    norm = mcolors.Normalize(vmin=steps[0], vmax=steps[-1])

    # Axis of symmetry indicator
    ax1.axvline(x=0, color="black", linestyle="-.", linewidth=1.0, alpha=0.8)

    for i, step in enumerate(steps[::skip_steps]):
        idx = i * skip_steps
        ring_defect = pattern_amp[idx] * np.exp(
            -((np.abs(x) - ring_radius[idx]) ** 2) / (pattern_width[idx] ** 2)
        )
        ax1.plot(x, base_shape + ring_defect, color=cmap_cropped(norm(step)))

    # Final optimized shape
    final_shape = base_shape + pattern_amp[-1] * np.exp(
        -((np.abs(x) - ring_radius[-1]) ** 2) / (pattern_width[-1] ** 2)
    )
    ax1.plot(x, final_shape, color="red", linewidth=2.0, label="Optimized")

    ax1.set_xlabel("$r$")
    ax1.set_ylabel("$h$")
    ax1.set_ylim(-0.15, 0.25)
    ax1.set_xlim(0, 0.8)
    ax1.legend(loc="best")

    # Add colorbar for steps
    sm = ScalarMappable(cmap=cmap_cropped, norm=norm)
    sm.set_array([])
    # shift bar to the top
    cbar = fig.colorbar(sm, ax=ax1, orientation="horizontal", pad=0.01, location="top")
    cbar.set_label("Optimization Step")

    # --- Panel 2: Loss Evolution (Middle) ---
    ax2.plot(steps, 1 + loss, color="black", linewidth=2.0, label="$1 - COR$")
    ax2.set_ylabel("$1 - COR$")
    ax2.grid(True, linestyle="--", alpha=0.5)
    # ax2.legend(loc="upper right")
    plt.setp(ax2.get_xticklabels(), visible=False)  # Hide x-ticks for the middle plot

    # shrink vertical space between middle and bottom plots
    plt.subplots_adjust(hspace=-0.1)

    # --- Panel 3: Parameters Evolution (Bottom) ---
    ax3.plot(steps, pattern_amp, color="black", linestyle="--", label="$A$")
    ax3.plot(steps, pattern_width, color="black", linestyle=":", label="$\\ell$")
    ax3.plot(steps, ring_radius, color="black", linestyle="-.", label="$r_d$")
    ax3.set_xlabel("Optimization Step")
    ax3.set_ylabel("Parameter\nValue")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="center right")

    plt.tight_layout()
    plt.savefig(
        "scripts/impact_training_evolution_figure.pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.1,
    )
    plt.show()


if __name__ == "__main__":
    path = (
        "/home/jacopo/Documents/phd_research/FSI_project/jax_ehl_3d/"
        "data_comparison/opt_cor_impact_50_steps_final.out"
    )
    steps, loss, pattern_amp, pattern_width, ring_radius, time = read_training_data(
        path
    )
    plot_publication_figure(steps, loss, pattern_amp, pattern_width, ring_radius)
