import csv
import os
import sys
import time
from functools import partial

import jax
import jax.numpy as jnp

# Allow running this file directly from any directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GridConfig, IntegrationScheme, PhysicsConfig
from src.physics.elasticity import precompute_elastic_kernels
from src.physics.lubrication import (
    build_conductivity_hierarchy,
    compute_face_conductivities,
)
from src.physics.residuals import apply_linear_operator, build_rhs
from src.solvers.krylov_diagnostics import cg_diagnostic
from src.solvers.linear import (
    build_dense_elastic_matrix,
    build_dense_fluid_matrix,
    get_multigrid_levels,
    v_cycle,
)

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnames=["maxiter", "use_gmg", "grid_cfg"])
def solve_pressure_benchmark(
    p_guess: jnp.ndarray,
    w_old: jnp.ndarray,
    h_old: jnp.ndarray,
    v_guess: float,
    k_fft: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
    cfg: PhysicsConfig,
    grid_cfg: GridConfig,
    use_gmg: bool,
    tol: float = 1e-6,
    maxiter: int = 1000,
):
    def A_op(p):
        return apply_linear_operator(p, h_old, k_fft, dt, dx, stokes)

    if use_gmg:
        multigrid_levels = get_multigrid_levels(grid_cfg)
        h3_hierarchy = build_conductivity_hierarchy(h_old, levels=multigrid_levels)

        n_coarsest = grid_cfg.N // (2 ** (multigrid_levels - 1))
        k_fft_coarsest = precompute_elastic_kernels(
            n_coarsest, grid_cfg.dx * (2 ** (multigrid_levels - 1))
        )
        dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, n_coarsest)
        dx_coarsest = dx * (2 ** (multigrid_levels - 1))
        dense_fluid_matrix = build_dense_fluid_matrix(
            h3_hierarchy[-1], dx_coarsest, dt, stokes
        )

        A_dense = dense_elastic_matrix + dense_fluid_matrix
        A_cho_mat, _ = jax.scipy.linalg.cho_factor(A_dense)

        faces_hierarchy = tuple(compute_face_conductivities(h3) for h3 in h3_hierarchy)

        def M_op(x):
            return v_cycle(
                x,
                faces_hierarchy,
                A_cho_mat,
                dt,
                dx,
                stokes,
                level=0,
                max_levels=multigrid_levels,
            )

    else:
        M_op = None

    b = build_rhs(w_old, v_guess, dt, h_old=h_old, dx=dx, cfg=cfg)

    p_new, info = cg_diagnostic(A_op, b, x0=p_guess, tol=tol, maxiter=maxiter, M=M_op)
    return p_new, info


def run_benchmark(num_runs=10):
    grid_sizes = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]

    dt = 0.005
    stokes = 100.0
    v_guess = -1.0
    cfg = PhysicsConfig(scheme=IntegrationScheme.INERTIAL)

    with open("benchmarks/gmg_scaling_benchmark.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["N", "Preconditioner", "Avg_Time_s", "Iterations", "Residual", "Converged"]
        )

        for N in grid_sizes:
            L = 4.0
            dx = L / N
            x = jnp.linspace(-L / 2, L / 2, N, endpoint=False) + dx / 2
            X, Y = jnp.meshgrid(x, x, indexing="ij")
            grid_cfg = GridConfig(N=N, L=L)

            h_old = 0.05 + 0.5 * (X**2 + Y**2)
            w_old = jnp.zeros_like(h_old)
            p_guess = jnp.zeros_like(h_old)

            k_fft = precompute_elastic_kernels(N, dx)

            for use_gmg in [False, True]:
                # Warm-up (Force JIT compilation)
                t0_jit = time.time()
                _p, _info = solve_pressure_benchmark(
                    p_guess,
                    w_old,
                    h_old,
                    v_guess,
                    k_fft,
                    dt,
                    dx,
                    stokes,
                    cfg,
                    grid_cfg,
                    use_gmg,
                )
                jax.block_until_ready(_p)
                print(f"JIT Compilation Time: {time.time() - t0_jit:.2f}s")

                # Break early if unconditioned solver fails hard at large N
                if not use_gmg and not _info["converged"] and N >= 512:
                    print(
                        "Skipping timing runs: Solver failed to converge during warmup."
                    )
                    continue

                # Timed Execution Loop
                total_time = 0.0
                for _ in range(num_runs):
                    t0_run = time.time()
                    p_new, info = solve_pressure_benchmark(
                        p_guess,
                        w_old,
                        h_old,
                        v_guess,
                        k_fft,
                        dt,
                        dx,
                        stokes,
                        cfg,
                        grid_cfg,
                        use_gmg,
                    )
                    jax.block_until_ready(p_new)
                    total_time += time.time() - t0_run

                avg_time = total_time / num_runs

                writer.writerow(
                    [
                        N,
                        "GMG" if use_gmg else "None",
                        f"{avg_time:.4f}",
                        info["iterations"],
                        f"{info['rel_residual']:.2e}",
                        info["converged"],
                    ]
                )


if __name__ == "__main__":
    run_benchmark()
