"""Per-level Haar dispatch A/B: is the per-level criterion beneficial?

Compares four GMG preconditioner arms -- legacy K_00 diagonal at every
level (GMG), the uniform Haar detail split (GMG+haar), the incumbent
top-level dispatch (GMG+top: one runtime cond picks a fully-specialized
uniform cycle from the level-0 criterion alone, the pre-per-level
production design), and the production per-level haar_level_pred dispatch
(GMG+auto) -- on gap states whose elasticity-dominated transition band
falls BETWEEN grid levels. Mechanism: the cell-level stiffness crossover
h*_l ~ dx_l doubles per level, so a pocket at h_min = c * h*_0 is
fluid-dominated on the fine grid (cheap SRJ smoother) while crossing the
balance on coarser levels (where the Haar detail split wins). The uniform
arms cannot serve both regimes at once; the auto arm mixes modes within
one cycle (the mixed hierarchy stays symmetric PSD, verified in
tests/test_preconditioner.py).

States:
    smooth   : 0.05 + 0.5*r^2 (control: all-legacy expected; auto == legacy)
    trans_c* : parabolic pocket h_min = c*h*, h_edge = 2.5*c*h*, radius L/5
               (discriminating family: mixed hierarchies, transition depth
               moves down the levels as c grows)
    deep     : benchmark_gmg deep pocket h_min=1e-4 (control: all-Haar
               expected; auto == haar)

Cold two-lane INERTIAL solves (production split via cg_diagnostic),
warm-start free, arithmetic identical to benchmark_gmg. Prints a table and
writes --out CSV. CPU-friendly at the default N=512.
"""

import argparse
import csv
import os
import sys
import time

# JAX reads the precision flag at import time; set it before ``import jax`` so
# ``src.constants`` builds float64 arrays (see docs/design/gotchas.rst).
os.environ.setdefault("JAX_ENABLE_X64", "True")

import jax
import jax.numpy as jnp

# Allow running this file directly from any directory; also makes the
# sibling benchmark_gmg importable when executed as a script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_gmg import (  # noqa: E402
    build_deep_state,
    build_hertz_pressure,
    build_smooth_state,
    h_star_crossover,
    make_grid,
    solve_pressure_benchmark,
)

from config import GridConfig, IntegrationScheme, PhysicsConfig  # noqa: E402
from src.physics.elasticity import (  # noqa: E402
    compute_deformation,
    precompute_elastic_kernels,
)
from src.physics.lubrication import build_conductivity_hierarchy  # noqa: E402
from src.solvers.linear import (  # noqa: E402
    build_dense_elastic_matrix,
    get_multigrid_levels,
    haar_level_pred,
)

jax.config.update("jax_enable_x64", True)


def build_transition_state(X, Y, L: float, h_min: float, h_edge: float):
    """Parabolic pocket with C1 edge blend (build_deep_state's shape family)
    with the depth scaled relative to the fine-grid crossover h*."""
    R = jnp.sqrt(X**2 + Y**2)
    a = L / 5.0
    w_blend = a / 3.0
    pocket = h_min + (h_edge - h_min) * (R / a) ** 2
    bulk_rise = h_edge + (1.0 - h_edge) * (1.0 - jnp.exp(-(((R - a) / w_blend) ** 2)))
    return jnp.where(R < a, pocket, bulk_rise)


def auto_flags(h: jnp.ndarray, dx: float, dt: float, stokes: float) -> tuple:
    """Recompute the production per-level dispatch flags for the printout
    (same construction as solve_pressure_benchmark's haar_auto arm)."""
    max_levels = get_multigrid_levels(GridConfig(N=h.shape[0], L=h.shape[0] * dx))
    h3_hierarchy = build_conductivity_hierarchy(h, levels=max_levels)
    h_hierarchy = (h,) + tuple(
        jnp.cbrt(jnp.maximum(h3, 0.0)) for h3 in h3_hierarchy[1:]
    )
    return tuple(
        bool(haar_level_pred(h_hierarchy[lvl], dx * (2**lvl), dt, stokes))
        for lvl in range(max_levels - 1)
    )


def run_probe(
    N: int = 512,
    num_runs: int = 3,
    factors: tuple = (1.0, 2.0, 4.0, 8.0),
    out_file: str = "benchmarks/haar_per_level_dispatch.csv",
):
    L = 4.0
    dt = 0.005
    stokes = 100.0
    cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL, mass=1.5708, target_load=2.0 * jnp.pi / 3.0
    )
    grid_cfg = GridConfig(N=N, L=L)
    dx = grid_cfg.dx
    h_star = h_star_crossover(grid_cfg, dt, stokes)

    k_fft = precompute_elastic_kernels(N, dx)
    multigrid_levels = get_multigrid_levels(grid_cfg)
    n_coarsest = N // (2 ** (multigrid_levels - 1))
    k_fft_coarsest = precompute_elastic_kernels(
        n_coarsest, dx * (2 ** (multigrid_levels - 1))
    )
    dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, n_coarsest)

    _, X, Y = make_grid(N, L)
    p_bump = build_hertz_pressure(X, Y, L, L / 5.0, float(cfg.target_load))
    w_old = compute_deformation(p_bump, k_fft)
    del X, p_bump

    states = [("smooth", build_smooth_state(*make_grid(N, L)[1:]))]
    for c in factors:
        states.append(
            (
                f"trans_c{c:g}",
                build_transition_state(
                    *make_grid(N, L)[1:], L, c * h_star, 2.5 * c * h_star
                ),
            )
        )
    states.append(("deep", build_deep_state(*make_grid(N, L)[1:], L)))

    variants = [
        ("GMG", dict(haar=False)),
        ("GMG+haar", dict(haar=True)),
        ("GMG+top", dict(haar_top=True)),
        ("GMG+auto", dict(haar_auto=True)),
    ]

    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "N",
                "State",
                "Preconditioner",
                "Iters_p0",
                "Iters_pV",
                "Avg_Time_s",
                "Converged",
                "Residual",
                "h_star",
                "AutoFlags",
            ]
        )

        print(f"N={N} L={L} dt={dt} stokes={stokes} h*_0={h_star:.4e}")
        print(f"multigrid levels={multigrid_levels} (coarsest {n_coarsest})\n")
        header = (
            f"{'State':<10} {'Precond':<10} {'p0':>5} {'pV':>5} "
            f"{'time_s':>8} {'conv':>5}"
        )
        print(header)
        print("-" * len(header))

        for state_name, h_old in states:
            flags = auto_flags(h_old, dx, dt, stokes)
            flag_str = "".join("H" if b else "." for b in flags)
            print(f"{state_name:<10} auto flags = {flag_str}")
            p_guess = jnp.zeros_like(h_old)

            for precond_label, arm_kwargs in variants:
                # Warm-up (forces JIT compilation; one executable per arm --
                # static flags specialize, traced auto flags compile both
                # cond branches once)
                solve_pressure_benchmark(
                    p_guess,
                    w_old,
                    h_old,
                    k_fft,
                    dense_elastic_matrix,
                    dt,
                    dx,
                    stokes,
                    cfg,
                    grid_cfg,
                    True,
                    **arm_kwargs,
                )

                total_time = 0.0
                info0 = infoV = None
                res = None
                for _ in range(num_runs):
                    t0 = time.perf_counter()
                    p0, pV, info0, infoV, _, res = solve_pressure_benchmark(
                        p_guess,
                        w_old,
                        h_old,
                        k_fft,
                        dense_elastic_matrix,
                        dt,
                        dx,
                        stokes,
                        cfg,
                        grid_cfg,
                        True,
                        **arm_kwargs,
                    )
                    jax.block_until_ready((p0, pV))
                    total_time += time.perf_counter() - t0
                avg_time = total_time / num_runs

                converged = bool(info0["converged"] & infoV["converged"])
                writer.writerow(
                    [
                        N,
                        state_name,
                        precond_label,
                        info0["iterations"],
                        infoV["iterations"],
                        f"{avg_time:.4f}",
                        converged,
                        f"{float(res):.2e}",
                        f"{h_star:.3e}",
                        "".join("H" if b else "." for b in flags),
                    ]
                )
                print(
                    f"{state_name:<10} {precond_label:<10} "
                    f"{info0['iterations']:>5} {infoV['iterations']:>5} "
                    f"{avg_time:>8.3f} {str(converged):>5}"
                )
            print()

    print(f"Wrote {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=512)
    parser.add_argument("--num_runs", type=int, default=3)
    parser.add_argument(
        "--factors", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0]
    )
    parser.add_argument(
        "--out", type=str, default="benchmarks/haar_per_level_dispatch.csv"
    )
    run_args = parser.parse_args()
    run_probe(
        N=run_args.N,
        num_runs=run_args.num_runs,
        factors=tuple(run_args.factors),
        out_file=run_args.out,
    )
