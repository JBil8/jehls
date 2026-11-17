"""Inspect an optimization run's chunk-history artifact (check_mlruns).

Accepts either a step-history NPZ path (as logged per step by
optimization.runner) or an MLflow run UUID, in which case the artifact is
resolved from ``mlruns/*/<uuid>/artifacts/``. The NPZ arrays are positional
(``arr_0..arr_N``); they are mapped to the ``ChunkHistory`` field names.

Prints a convergence / steady-state report (relative residual vs CG
tolerance, Fx settling time and tail drift, hmin floor) and plots the
physical fields against time. The ``n_iter_p0``/``n_iter_pV``/``converged``
arrays are -1 sentinels under stock CG (the optimization path rejects
``--count_iterations``), so they are reported but not plotted.

Usage:
    uv run python scripts/check_mlruns.py <npz_path | run_uuid> [--tol 1e-7]
                                          [--step N] [--list] [--out PNG]
"""

import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# Allow running this file directly from any directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.state import ChunkHistory

# The NPZ arrays are positional, in ChunkHistory field order
FIELDS = list(ChunkHistory._fields)
DIAGNOSTIC_FIELDS = ("n_iter_p0", "n_iter_pV", "converged")
PLOTTED_FIELDS = tuple(f for f in FIELDS if f != "t" and f not in DIAGNOSTIC_FIELDS)


def resolve_npz(target: str, step: int | None, list_only: bool) -> str | None:
    """Accepts an NPZ path directly, or an MLflow run UUID whose artifacts
    live under ``mlruns/*/<uuid>/artifacts/``."""
    if os.path.isfile(target):
        return target
    pattern = os.path.join("mlruns", "*", target, "artifacts", "step_*_history.npz")
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None
    if list_only:
        for path in paths:
            print(path)
        return None
    if step is None:
        return paths[-1]
    matches = [p for p in paths if f"step_{step:03d}_" in os.path.basename(p)]
    if not matches:
        raise SystemExit(
            f"No artifact for step {step}; available: "
            + ", ".join(os.path.basename(p) for p in paths)
        )
    return matches[0]


def load_history(npz_path: str) -> dict[str, np.ndarray]:
    data = np.load(npz_path)
    keys = list(data.files)
    if keys == [f"arr_{i}" for i in range(len(keys))] and len(keys) == len(FIELDS):
        return {name: data[f"arr_{i}"] for i, name in enumerate(FIELDS)}
    print(f"WARNING: unexpected artifact layout {keys}; using raw keys")
    return {k: data[k] for k in keys}


def print_report(npz_path: str, d: dict[str, np.ndarray], tol: float) -> None:
    n = len(next(iter(d.values())))
    print(f"\n=== {os.path.basename(npz_path)}: {n} samples ===")

    for name, arr in d.items():
        if np.any(~np.isfinite(arr)):
            print(f"  FAILED: NaN/Inf detected in {name}")

    if "residual" in d:
        r = d["residual"]
        print(
            f"residual (tol={tol:.0e}): max={r.max():.2e}  "
            f"median={np.median(r):.2e}  frac>tol={(r > tol).mean():.2%}"
        )

    if "Fx" in d:
        fx = d["Fx"]
        tail = fx[int(0.8 * n) :]
        level = tail.mean()
        bad = np.abs(fx - level) >= 0.01 * abs(level)
        if bad.any():
            settle = int(bad.nonzero()[0].max()) + 1
        else:
            settle = 0
        drift = (tail.max() - tail.min()) / (abs(level) + 1e-15)
        if settle >= n:
            print("Fx: never enters the 1% steady band")
        else:
            t = d.get("t")
            t_settle = f"t={t[settle]:.2f}" if t is not None else f"sample {settle}"
            print(
                f"Fx: settles (1% band) from {t_settle}  "
                f"tail mean={level:.5f}  tail drift={drift:.2e}"
            )

    if "hmin" in d:
        print(f"hmin: min={d['hmin'].min():.4f} (interpenetration guard)")

    present = [f for f in DIAGNOSTIC_FIELDS if f in d]
    if present:
        if all(float(d[f][0]) == -1.0 for f in present):
            print(
                f"diagnostics {present}: -1 sentinels (stock CG; "
                "--count_iterations is rejected for optimization) — not plotted"
            )
        else:
            print(
                "diagnostics:",
                {f: float(np.mean(d[f])) for f in present},
            )


def plot_history(
    d: dict[str, np.ndarray], npz_path: str, tol: float, out: str | None
) -> None:
    t = d.get("t")
    x = t if t is not None else np.arange(len(next(iter(d.values()))))
    xlabel = "t" if t is not None else "sample"

    present = [f for f in PLOTTED_FIELDS if f in d]
    fig, axes = plt.subplots(
        len(present), 1, figsize=(10, 2.2 * len(present)), sharex=True
    )
    for ax, name in zip(axes, present, strict=True):
        arr = d[name]
        ax.plot(x, arr, lw=1.2)
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.4)
        if name == "residual":
            ax.set_yscale("log")
            ax.axhline(tol, color="red", ls="--", lw=1, label=f"tol={tol:.0e}")
            ax.legend(loc="upper right")
        if np.any(~np.isfinite(arr)):
            ax.set_title(
                f"FAILED: NaN/Inf detected in {name}", color="red", fontweight="bold"
            )
    axes[-1].set_xlabel(xlabel)
    fig.suptitle(f"Simulation history: {os.path.basename(npz_path)}")
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
        print(f"saved {out}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("target", help="step-history NPZ path or MLflow run UUID")
    parser.add_argument(
        "--tol", type=float, default=1e-7, help="CG tolerance for the report/hline"
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="artifact step index when target is a run UUID (default: latest)",
    )
    parser.add_argument(
        "--list", action="store_true", help="list available step artifacts and exit"
    )
    parser.add_argument("--out", type=str, default=None, help="save the figure here")
    args = parser.parse_args()

    if args.list:
        resolve_npz(args.target, args.step, list_only=True)
        sys.exit(0)

    npz_path = resolve_npz(args.target, args.step, list_only=False)
    if npz_path is None:
        print(f"No history artifact found for {args.target!r}")
        sys.exit(1)

    history = load_history(npz_path)
    print_report(npz_path, history, args.tol)
    plot_history(history, npz_path, args.tol, args.out)
