"""GMG conditioning benchmark: cold two-lane INERTIAL solve (production split).

Measures the geometric-multigrid preconditioner on the *production* pressure
split: b0 = w_old (elastic memory from a Hertz-like load) and bV = -dt*1
(unit squeeze), solved by two cg_diagnostic calls sharing one operator and
one M_op, then superposed with the INERTIAL velocity update -- the same
structure as solve_pressure's INERTIAL branch, minus warm starts (no time
history exists for a static state).

Three gap states per grid size:
    smooth : 0.05 + 0.5*r^2 (legacy arm; fluid-dominated, comparable to the
             historical gmg_scaling_benchmark CSVs)
    deep   : parabolic pocket h_min=1e-4, h_edge=1e-3, radius L/5 -- the whole
             contact is elasticity-dominated (D_f/K_00 <= ~1e-5) at every
             benchmarked N, and harsher as N grows (h* ~ dx).
    rough  : deep pocket + fractal roughness (RMS = 10% of h_edge, production
             Hurst spectrum, seed --rough_seed) -- heterogeneous asperity
             contacts, the closest static proxy to the production deep-impact
             contact; sub-h_min pinch-offs floored at 1e-5.
The resolved crossover h* = (K_00*dx^2/(dt*stokes))^(1/3) is recorded per row.

Preconditioner variants (identical across states): unconditioned baseline,
GMG with the legacy exact K_00 diagonal at every level, and the Haar detail
split (uniform per-level hierarchy: smooth/rough validate no regression away
from the pure elastic limit, deep quantifies the win). Passing --with_auto
appends the production per-level haar_level_pred dispatch (the mixing rules
of haar_margin/r_contact are exposed as CLI flags) as a fourth GMG+auto arm;
the incumbent top-level dispatch remains the haar_top arm -- both static
dispatch arms are exercised by benchmark_haar_levels.py. The former
GMG+adaptive arm was removed: measured inert on the deep pocket and the
elastic-weight mechanism is slated for removal.
"""

import argparse
import csv
import os
import sys
import time
from functools import partial

# JAX reads the precision flag at import time; set it before ``import jax`` so
# ``src.constants`` builds float64 arrays (see docs/design/gotchas.rst).
os.environ.setdefault("JAX_ENABLE_X64", "True")

import jax
import jax.numpy as jnp

# Allow running this file directly from any directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GridConfig, IntegrationScheme, PhysicsConfig, ShapeConfig
from src.geometry import apply_fractal_roughness
from src.physics.elasticity import (
    boussinesq_cell_k0,
    boussinesq_detail_k,
    compute_deformation,
    precompute_elastic_kernels,
)
from src.physics.lubrication import build_conductivity_hierarchy
from src.physics.residuals import apply_linear_operator, build_rhs
from src.solvers.krylov_diagnostics import cg_diagnostic
from src.solvers.linear import (
    build_dense_elastic_matrix,
    build_dense_fluid_matrix,
    get_multigrid_levels,
    haar_level_pred,
    v_cycle,
)

jax.config.update("jax_enable_x64", True)


def make_grid(N: int, L: float):
    dx = L / N
    x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    return x, X, Y


def build_smooth_state(X, Y):
    """Legacy benchmark gap: smooth parabola, fluid-dominated at all N."""
    return 0.05 + 0.5 * (X**2 + Y**2)


def build_deep_state(X, Y, L: float, h_min: float = 1e-4, h_edge: float = 1e-3):
    """Elasticity-dominated parabolic pocket: the contact disk (radius L/5)
    sits below the h* crossover at every benchmarked N. C1-continuous at the
    contact edge (matching values and slopes)."""
    R = jnp.sqrt(X**2 + Y**2)
    a = L / 5.0
    w_blend = a / 3.0
    pocket = h_min + (h_edge - h_min) * (R / a) ** 2
    bulk_rise = h_edge + (1.0 - h_edge) * (1.0 - jnp.exp(-(((R - a) / w_blend) ** 2)))
    return jnp.where(R < a, pocket, bulk_rise)


def build_rough_deep_state(
    X, Y, L: float, key, h_min: float = 1e-4, h_edge: float = 1e-3
):
    """Deep pocket + fractal roughness (production's own spectral generator,
    Hurst-exponent PSD, band-limited to protect the Reynolds equation; RMS
    normalized to roughness_amp = 10% of h_edge). The asperities create a
    heterogeneous conductivity field with strong within-block contrast --
    the closest static proxy to the production deep-impact contact
    (run_01900a). Isolated sub-h_min pinch-offs are floored at 1e-5 (the
    asperity-contact state: fluid diagonal -> 0, maximally elastic)."""
    h = build_deep_state(X, Y, L, h_min, h_edge)
    rough_cfg = ShapeConfig(add_roughness=True, roughness_amp=0.1 * h_edge)
    h = apply_fractal_roughness(h, X, Y, rough_cfg, key)
    return jnp.maximum(h, 1e-5)


def build_hertz_pressure(X, Y, L: float, a: float, target_load: float) -> jnp.ndarray:
    """Hertz-like pressure bump scaled to the target load; its deformation
    seeds w_old so the b0 lane carries production-like elastic memory."""
    dx = L / X.shape[0]
    s = jnp.maximum(1.0 - (jnp.sqrt(X**2 + Y**2) / a) ** 2, 0.0)
    p = jnp.sqrt(s)
    return target_load / (jnp.sum(p) * dx**2) * p


def h_star_crossover(grid_cfg: GridConfig, dt: float, stokes: float) -> float:
    """Gap at which the fluid diagonal equals the elastic self-influence."""
    dx = grid_cfg.dx
    return (boussinesq_cell_k0(dx) * dx**2 / (dt * stokes)) ** (1.0 / 3.0)


@partial(
    jax.jit,
    static_argnames=["maxiter", "use_gmg", "haar", "haar_auto", "haar_top", "grid_cfg"],
)
def solve_pressure_benchmark(
    p_guess: jnp.ndarray,
    w_old: jnp.ndarray,
    h_old: jnp.ndarray,
    k_fft: jnp.ndarray,
    dense_elastic_matrix: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
    cfg: PhysicsConfig,
    grid_cfg: GridConfig,
    use_gmg: bool,
    haar: bool = False,
    haar_auto: bool = False,
    haar_top: bool = False,
    haar_margin: float = 2.0,
    r_contact: float = 0.32,
    tol: float = 1e-7,
    maxiter: int = 1000,
):
    def A_op(p):
        return apply_linear_operator(p, h_old, k_fft, dt, dx, stokes)

    if use_gmg:
        multigrid_levels = get_multigrid_levels(grid_cfg)
        h3_hierarchy = build_conductivity_hierarchy(h_old, levels=multigrid_levels)

        # Step-invariant preconditioner data (dense_elastic_matrix) is built
        # once per grid size in run_benchmark and passed in as a runtime arg,
        # exactly like production solve_pressure's "reuse when provided"
        # contract -- the timed region below contains only the genuinely
        # per-solve work: conductivity hierarchy, dense fluid matrix, the
        # A_dense sum and its Cholesky factorization (h changes per step, so
        # the factorization cannot be amortized), then the CG iterations.
        dx_coarsest = grid_cfg.dx * (2 ** (multigrid_levels - 1))
        dense_fluid_matrix = build_dense_fluid_matrix(
            h3_hierarchy[-1], dx_coarsest, dt, stokes
        )

        A_dense = dense_elastic_matrix + dense_fluid_matrix
        A_cho_mat, _ = jax.scipy.linalg.cho_factor(A_dense)

        h_hierarchy = (h_old,) + tuple(
            jnp.cbrt(jnp.maximum(h3, 0.0)) for h3 in h3_hierarchy[1:]
        )

        # Per-level dispatch tuples. Static arms pass Python-bool flags, so
        # the whole cycle specializes at trace time (uniform legacy or
        # uniform Haar, like the pre-dispatch haar= flag); haar_auto instead
        # evaluates the production per-level criterion on the traced gap
        # hierarchy, giving runtime jax.lax.cond dispatch per level.
        # haar_top is the incumbent pre-per-level production design: one
        # top-level runtime cond selects between two fully-specialized
        # uniform cycles, using the level-0 criterion only.
        assert sum(bool(b) for b in (haar, haar_auto, haar_top)) <= 1, (
            "arms are mutually exclusive"
        )
        n_intermediate = multigrid_levels - 1
        k_el_hierarchy = tuple(
            boussinesq_detail_k(dx * (2**lvl)) for lvl in range(n_intermediate)
        )
        k00_hierarchy = tuple(
            boussinesq_cell_k0(dx * (2**lvl)) for lvl in range(n_intermediate)
        )

        def run_cycle(x, haar_flags):
            return v_cycle(
                x,
                h_hierarchy,
                A_cho_mat,
                dt,
                dx,
                stokes,
                level=0,
                max_levels=multigrid_levels,
                haar_hierarchy=haar_flags,
                k_el_hierarchy=k_el_hierarchy,
                k00_hierarchy=k00_hierarchy,
            )

        if haar_auto:
            haar_hierarchy = tuple(
                haar_level_pred(
                    h_hierarchy[lvl],
                    dx * (2**lvl),
                    dt,
                    stokes,
                    haar_margin,
                    r_contact,
                )
                for lvl in range(n_intermediate)
            )

            def M_op(x):
                return run_cycle(x, haar_hierarchy)

        elif haar_top:
            haar_top_pred = haar_level_pred(
                h_old, dx, dt, stokes, haar_margin, r_contact
            )

            def M_op(x):
                return jax.lax.cond(
                    haar_top_pred,
                    lambda x_: run_cycle(x_, (True,) * n_intermediate),
                    lambda x_: run_cycle(x_, (False,) * n_intermediate),
                    x,
                )

        else:
            haar_hierarchy = (haar,) * n_intermediate

            def M_op(x):
                return run_cycle(x, haar_hierarchy)

    else:
        M_op = None

    # Two-lane INERTIAL split (production semantics, cold starts): b0 carries
    # the elastic memory w_old, bV the unit squeeze mode.
    b0 = build_rhs(w_old, 0.0, dt, h_old=h_old, dx=dx, cfg=cfg)
    bV = -dt * jnp.ones_like(h_old)

    p0, info0 = cg_diagnostic(A_op, b0, x0=p_guess, tol=tol, maxiter=maxiter, M=M_op)
    pV, infoV = cg_diagnostic(
        A_op, bV, x0=jnp.zeros_like(h_old), tol=tol, maxiter=maxiter, M=M_op
    )

    # INERTIAL superposition (v_guess = 0: no time history for a static state)
    load0 = jnp.sum(p0) * (dx * dx)
    loadV = jnp.sum(pV) * (dx * dx)
    v_new = dt * (load0 - cfg.target_load) / (cfg.mass - dt * loadV)
    p_new = p0 + v_new * pV

    b = b0 + v_new * bV
    residual_vec = b - A_op(p_new)
    final_residual = jnp.linalg.norm(residual_vec) / (jnp.linalg.norm(b) + 1e-15)

    return p0, pV, info0, infoV, v_new, final_residual


def run_benchmark(
    num_runs: int = 5,
    out_file: str = "benchmarks/gmg_scaling_benchmark.csv",
    grids=None,
    rough_seed: int = 0,
    with_auto: bool = False,
    haar_margin: float = 2.0,
    r_contact: float = 0.32,
):
    grid_sizes = (
        grids if grids is not None else [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    )

    dt = 0.005
    stokes = 100.0
    L = 4.0
    cfg = PhysicsConfig(
        scheme=IntegrationScheme.INERTIAL, mass=1.5708, target_load=2.0 * jnp.pi / 3.0
    )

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
            ]
        )

        for N in grid_sizes:
            grid_cfg = GridConfig(N=N, L=L)
            dx = grid_cfg.dx
            h_star = h_star_crossover(grid_cfg, dt, stokes)
            k_fft = precompute_elastic_kernels(N, dx)

            # Step-invariant GMG preconditioner data: built once per grid
            # size, outside the timed solves (production semantics --
            # main.py builds it once per run and passes it as a runtime arg)
            multigrid_levels = get_multigrid_levels(grid_cfg)
            n_coarsest = N // (2 ** (multigrid_levels - 1))
            k_fft_coarsest = precompute_elastic_kernels(
                n_coarsest, dx * (2 ** (multigrid_levels - 1))
            )
            dense_elastic_matrix = build_dense_elastic_matrix(
                k_fft_coarsest, n_coarsest
            )

            x, X, Y = make_grid(N, L)
            h_smooth = build_smooth_state(X, Y)
            h_deep = build_deep_state(X, Y, L)
            h_rough = build_rough_deep_state(X, Y, L, jax.random.PRNGKey(rough_seed))
            p_bump = build_hertz_pressure(X, Y, L, L / 5.0, float(cfg.target_load))
            # Elastic-memory seed: full float64 arithmetic, exactly like the
            # production w_old = compute_deformation(p, k_fft) (the padded-FFT
            # transient is ~45 GB at N=16384 -- run that size on a 180 GB
            # class device).
            w_old = compute_deformation(p_bump, k_fft)
            del X, Y, p_bump

            states = [
                ("smooth", h_smooth),
                ("deep", h_deep),
                ("rough", h_rough),
            ]

            # Preconditioner variants, identical across states: unconditioned
            # baseline, legacy GMG (exact K_00 diagonal at every level), and
            # the Haar detail split (uniform per-level hierarchy, so the whole
            # cycle specializes at trace time). --with_auto appends the
            # production per-level haar_level_pred dispatch as a fourth arm.
            # The adaptive elastic weight arm was removed:
            # measured inert on the deep pocket (26/27, 36/39 -- identical to
            # legacy GMG) and the weight mechanism is slated for removal.
            variants = [
                ("None", False, {}),
                ("GMG", True, {}),
                ("GMG+haar", True, {"haar": True}),
            ]
            if with_auto:
                variants.append(("GMG+auto", True, {"haar_auto": True}))

            for state_name, h_old in states:
                p_guess = jnp.zeros_like(h_old)

                for precond_label, use_gmg, arm_kwargs in variants:
                    # Warm-up (forces JIT compilation; one executable per
                    # variant -- haar is a static flag, so GMG+haar compiles
                    # its own program)
                    t0_jit = time.perf_counter()
                    p0, pV, info0, infoV, v_new, res = solve_pressure_benchmark(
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
                        use_gmg,
                        haar_margin=haar_margin,
                        r_contact=r_contact,
                        **arm_kwargs,
                    )
                    jax.block_until_ready((p0, pV))
                    print(
                        f"[warmup] N={N} state={state_name} precond={precond_label} "
                        f"compile {time.perf_counter() - t0_jit:.2f}s"
                    )

                    # Skip timing the unconditioned arm when it fails hard
                    converged = bool(info0["converged"] & infoV["converged"])
                    if not use_gmg and not converged and N >= 512:
                        print(
                            "Skipping timing: unconditioned "
                            "solver failed during warmup."
                        )
                        continue

                    total_time = 0.0
                    for _ in range(num_runs):
                        t0_run = time.perf_counter()
                        p0, pV, info0, infoV, v_new, res = solve_pressure_benchmark(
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
                            use_gmg,
                            haar_margin=haar_margin,
                            r_contact=r_contact,
                            **arm_kwargs,
                        )
                        jax.block_until_ready((p0, pV))
                        total_time += time.perf_counter() - t0_run

                    avg_time = total_time / num_runs

                    writer.writerow(
                        [
                            N,
                            state_name,
                            precond_label,
                            info0["iterations"],
                            infoV["iterations"],
                            f"{avg_time:.4f}",
                            bool(info0["converged"] & infoV["converged"]),
                            f"{float(res):.2e}",
                            f"{h_star:.3e}",
                        ]
                    )
                    print(
                        f"N={N} {state_name} {precond_label}: "
                        f"p0={info0['iterations']} pV={infoV['iterations']} "
                        f"{avg_time:.3f}s converged={converged} h*={h_star:.3e}"
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_runs", type=int, default=5)
    parser.add_argument("--rough_seed", type=int, default=0)
    parser.add_argument(
        "--out", type=str, default="benchmarks/gmg_scaling_benchmark.csv"
    )
    parser.add_argument(
        "--grids",
        type=int,
        nargs="+",
        default=[128, 256, 512, 1024, 2048, 4096, 8192, 16384],
    )
    parser.add_argument(
        "--with_auto",
        action="store_true",
        help="Append the production per-level haar_level_pred dispatch arm.",
    )
    parser.add_argument(
        "--haar_margin",
        type=float,
        default=2.0,
        help="Depth multiplier of the production dispatch criterion.",
    )
    parser.add_argument(
        "--r_contact",
        type=float,
        default=0.32,
        help="Elastic-footprint radius threshold of the dispatch criterion.",
    )
    run_args = parser.parse_args()
    run_benchmark(
        num_runs=run_args.num_runs,
        out_file=run_args.out,
        grids=run_args.grids,
        rough_seed=run_args.rough_seed,
        with_auto=run_args.with_auto,
        haar_margin=run_args.haar_margin,
        r_contact=run_args.r_contact,
    )
