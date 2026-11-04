"""Per-solve CG iteration statistics from a ``--count_iterations`` run.

Takes the same CLI arguments as the simulation (run dir resolved via the
param hash, like the visualization script). Prints a summary table (per-lane
iteration distribution, convergence rate, lane balance, thin-film/bulk phase
split, max-iter truncation) and optionally saves a trajectory overlay
(iterations vs h_min / |V|) next to data.h5.

Usage:
    uv run python scripts/iteration_stats.py --scenario impact [main.py args] [--plot]
"""

import os
import sys

import h5py
import numpy as np

# Allow running this file directly from any directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.cli import get_parser, setup_run_env


def _print_lane(name: str, iters: np.ndarray, max_iter: int) -> None:
    truncated = int(np.sum(iters > max_iter))
    print(
        f"  {name:3s}: mean={iters.mean():6.1f}  median={np.median(iters):5.0f}  "
        f"p95={np.percentile(iters, 95):5.0f}  min={iters.min():4.0f}  "
        f"max={iters.max():4.0f}  (>max_iter: {truncated})"
    )


def print_summary(i0, iV, ok, hmin, max_iter: int) -> None:
    n_steps = len(i0)
    print(f"Steps recorded: {n_steps} (max_iter = {max_iter})")
    _print_lane("p0", i0, max_iter)
    _print_lane("pV", iV, max_iter)
    print(f"  total/step: mean={(i0 + iV).mean():.1f}  max={(i0 + iV).max():.0f}")
    print(f"  converged:  {ok.mean() * 100:.1f}%")
    if (ok == 0).any():
        first_bad = int(np.argmax(ok == 0))
        print(f"  WARNING: unconverged solves present (first at step {first_bad})")

    # Lane balance: sequential cost is i0 + iV, so a persistent imbalance
    # means one lane dominates the per-step solve time
    imbalance = np.abs(i0 - iV) / np.maximum(i0 + iV, 1)
    print(
        f"  lane balance: mean |p0-pV|/(p0+pV) = {imbalance.mean():.2f} "
        f"({'balanced' if imbalance.mean() < 0.3 else 'imbalanced'})"
    )

    # Phase split: the Reynolds operator stiffens as the film thins (h^3
    # conductivity), so iteration spikes are expected in the thin-film phase.
    # Comparing the two phases separates genuine near-contact stiffness from
    # a uniformly weak preconditioner.
    thin = hmin <= np.median(hmin)
    for name, i in (("p0", i0), ("pV", iV)):
        print(
            f"  phase split {name}: thin-film = {i[thin].mean():5.1f}  "
            f"bulk = {i[~thin].mean():5.1f} iters"
        )


def plot_trajectory(data_path: str, t, i0, iV, ok, hmin, V) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("--plot requires matplotlib") from exc

    fig, (ax_it, ax_ph) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

    ax_it.plot(t, i0, lw=1, label="p0 (base)")
    ax_it.plot(t, iV, lw=1, label="pV (squeeze)")
    unconverged = ok == 0
    if unconverged.any():
        ax_it.plot(t[unconverged], i0[unconverged], "rx", label="unconverged")
    ax_it.set_ylabel("CG iterations")
    ax_it.legend(loc="upper right")
    ax_it.grid(alpha=0.3)

    ax_ph.plot(t, hmin, lw=1, color="k", label="h_min")
    ax_ph.plot(t, np.abs(V), lw=1, color="tab:red", label="|V|")
    ax_ph.set_xlabel("time")
    ax_ph.set_ylabel("h_min / |V|")
    ax_ph.legend(loc="upper right")
    ax_ph.grid(alpha=0.3)

    out_path = os.path.join(os.path.dirname(data_path), "iterations.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Trajectory plot saved to {out_path}")


def main() -> None:
    parser = get_parser()
    parser.description = __doc__
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a trajectory overlay PNG next to data.h5",
    )
    args = parser.parse_args()

    target_dir = setup_run_env(args)
    data_file = os.path.join(target_dir, "data.h5")
    if not os.path.exists(data_file):
        print(f"Error: No simulation data found at {data_file}")
        sys.exit(1)

    with h5py.File(data_file, "r") as f:
        t = f["time"][:]
        i0 = f["n_iter_p0"][:]
        iV = f["n_iter_pV"][:]
        ok = f["converged"][:]
        hmin = f["h_minimum"][:]
        V = f["V"][:]
        max_iter = int(f.attrs.get("sim_max_iter", args.max_iter))

    if np.all(i0 == -1) or np.all(iV == -1):
        raise SystemExit(
            "n_iter columns are -1 sentinels: this run was not recorded with "
            "--count_iterations True (or data.h5 was overwritten by a "
            "non-diagnostic run sharing the same run dir)"
        )

    print(f"Iteration statistics from {data_file}")
    print_summary(i0, iV, ok, hmin, max_iter)

    if args.plot:
        plot_trajectory(data_file, t, i0, iV, ok, hmin, V)


if __name__ == "__main__":
    main()
