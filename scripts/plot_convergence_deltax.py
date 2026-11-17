import copy
import os
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

# Allow running this file directly from any directory (e.g. `uv run python scripts/...`)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.cli import get_parser, setup_run_env


def restrict_field(p_fine: np.ndarray, target_N: int) -> np.ndarray:
    """
    Restricts a fine grid to a target coarse grid using 4-to-1 block averaging.
    This guarantees exact volume-weighted cell center alignment.
    """
    current_N = p_fine.shape[0]
    p = p_fine
    while current_N > target_N:
        p = p.reshape(current_N // 2, 2, current_N // 2, 2).mean(axis=(1, 3))
        current_N //= 2
    return p


def main():
    parser = get_parser()
    base_args = parser.parse_args()

    reference_N = 4096
    coarse_Ns = [64, 128, 256, 512, 1024, 2048]
    L = base_args.L if hasattr(base_args, "L") else 4.0

    #  Resolve and Load the Reference Data
    ref_args = copy.deepcopy(base_args)
    ref_args.N = reference_N
    ref_dir = setup_run_env(ref_args)
    ref_file = os.path.join(ref_dir, "data.h5")
    print(f"Reference (N={reference_N}): {ref_file}")

    if not os.path.exists(ref_file):
        print(f"FATAL: Reference data not found at {ref_file}")
        sys.exit(1)

    with h5py.File(ref_file, "r") as f:
        p_ref = f["p_snapshots"][-1]
        h_ref = f["h_snapshots"][-1]

    errors_p = []
    errors_h = []
    dx_vals = []

    # 2. Sweep Coarse Grids and Compute Error
    for N in coarse_Ns:
        curr_args = copy.deepcopy(base_args)
        curr_args.N = N
        curr_dir = setup_run_env(curr_args)
        curr_file = os.path.join(curr_dir, "data.h5")
        print(f"Coarse     (N={N:4d}): {curr_file}")

        if not os.path.exists(curr_file):
            print(f"FATAL: Coarse data not found at {curr_file}")
            sys.exit(1)

        with h5py.File(curr_file, "r") as f:
            p_coarse = f["p_snapshots"][-1]
            h_coarse = f["h_snapshots"][-1]

        # Restrict the N=2048 grid down to the current N
        dx = L / N

        # Restrict the N=2048 grid down to the current N
        p_ref_restricted = restrict_field(p_ref, N)
        h_ref_restricted = restrict_field(h_ref, N)

        # Compute true integral L2 error
        error_p = np.sqrt(np.sum((p_coarse - p_ref_restricted) ** 2)) * dx
        errors_p.append(error_p)

        error_h = np.sqrt(np.sum((h_coarse - h_ref_restricted) ** 2)) * dx
        errors_h.append(error_h)

        dx_vals.append(dx)

        print(
            f"N={N:4d} | dx={dx:.5f} | L2 Error (p)={error_p:.5e}"
            f" | L2 Error (h)={error_h:.5e}"
        )

    # 3. Plotting
    errors_p = np.array(errors_p)
    errors_h = np.array(errors_h)
    dx_vals = np.array(dx_vals)

    # Calculate observed convergence order (slope on log-log plot)
    fit = np.polyfit(np.log(dx_vals), np.log(errors_p), 1)
    order_p = fit[0]

    fit = np.polyfit(np.log(dx_vals), np.log(errors_h), 1)
    order_h = fit[0]

    plt.figure(figsize=(4.5, 4))
    plt.loglog(
        dx_vals,
        errors_p,
        "ko-",
        linewidth=2,
        label=rf"$e_p \approx \Delta x^{{{order_p:.2f}}}$",
    )

    # Plot theoretical O(dx^2) reference line aligned with the coarsest point
    plt.loglog(
        dx_vals,
        errors_h,
        "bo-",
        linewidth=2,
        label=rf"$e_h \approx \Delta x^{{{order_h:.2f}}}$",
    )
    # # Plot theoretical O(dx^2) reference line aligned with the coarsest point
    # ideal_errors = errors_h[0] * (dx_vals / dx_vals[0]) ** 2
    # plt.loglog(
    #     dx_vals,
    #     ideal_errors,
    #     "r--",
    #     linewidth=1.5,
    #     label=r"Theoretical $\mathcal{O}(\Delta x^2)$",
    # )

    plt.xlabel(r"$\Delta x$")
    plt.ylabel(r"$L_2$ Error")
    # plt.title("Spatial Convergence of EHL Solver")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # Save one level above the specific run directories
    save_path = os.path.join(os.path.dirname(ref_dir), "spatial_convergence.png")
    plt.savefig(save_path, dpi=300)
    print(f"Convergence plot saved to {save_path}")


if __name__ == "__main__":
    main()
