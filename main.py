"""Simulation entry point: CLI -> setup -> initialization -> chunked loop.

Compiles the jitted chunk step once, streams results to ``data.h5`` and stops
early on NaN or on inertial rebound. Run ``python main.py --help`` for the
full CLI, which is generated from the config dataclasses.
"""

import os

# Force JAX to use 64-bit precision at the environment level before it loads
os.environ["JAX_ENABLE_X64"] = "True"

import time

import jax
import jax.numpy as jnp
import jax.profiler
from tqdm import tqdm

from config import (
    GridConfig,
    IntegrationScheme,
    PatternConfig,
    PhysicsConfig,
    ShapeConfig,
    SimulationConfig,
)
from src.constants import NUM_PROFILE_SNAPSHOTS
from src.physics.elasticity import precompute_elastic_kernels
from src.physics.engine import make_chunk_step
from src.physics.initialization import run_initialization_phase, setup_domain
from src.solvers.linear import build_dense_elastic_matrix, get_multigrid_levels
from src.utils.cli import (
    build_config,
    get_parser,
    save_run_config,
    setup_run_env,
    validate_execution_config,
)
from src.utils.io import StateRecorder, redirect_output

jax.config.update("jax_enable_x64", True)


def main():
    """Run one simulation from the command line."""
    print(f"Running on Device: {jax.devices()}")

    # ----------------- CONFIGURATION -----------------
    parser = get_parser()
    args = parser.parse_args()

    if args.debug_nans:
        jax.config.update("jax_debug_nans", True)

    try:
        grid_cfg = build_config(args, GridConfig)
        phys_cfg = build_config(args, PhysicsConfig)
        shape_cfg = build_config(args, ShapeConfig)
        pattern_cfg = build_config(args, PatternConfig)
        sim_cfg = build_config(args, SimulationConfig)
        validate_execution_config(grid_cfg, shape_cfg, pattern_cfg, sim_cfg)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    multigrid_levels = get_multigrid_levels(grid_cfg)

    run_dir = setup_run_env(args, require_fresh=True)
    save_run_config(run_dir, args)
    redirect_output(run_dir)

    # ----------------- SETUP -----------------
    _x, X, Y, _base_shape, static_shape, k_fft = setup_domain(
        grid_cfg, shape_cfg, jax.random.PRNGKey(sim_cfg.seed)
    )
    del _base_shape  # dead once static_shape exists; frees an (N, N) f64 buffer

    # Step-invariant preconditioner data, built once for the whole run
    n_coarsest = grid_cfg.N // (2 ** (multigrid_levels - 1))
    k_fft_coarsest = precompute_elastic_kernels(
        n_coarsest, grid_cfg.dx * (2 ** (multigrid_levels - 1))
    )
    dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, n_coarsest)

    # Initialize the direct-to-disk recorder
    recorder = StateRecorder(
        filename=os.path.join(run_dir, "data.h5"),
        grid_cfg=grid_cfg,
        phys_cfg=phys_cfg,
        shape_cfg=shape_cfg,
        pattern_cfg=pattern_cfg,
        sim_cfg=sim_cfg,
    )

    # ----------------- INITIALIZATION PHASE -----------------
    state = run_initialization_phase(
        X,
        Y,
        static_shape,
        k_fft,
        grid_cfg,
        phys_cfg,
        shape_cfg,
        pattern_cfg,
        sim_cfg,
        dense_elastic_matrix=dense_elastic_matrix,
    )

    # ----------------- MAIN SIMULATION LOOP -----------------
    platform = jax.devices()[0].platform
    print(f"Compiling {platform} chunk loop...")
    chunk_step_fn = jax.jit(make_chunk_step(pattern_cfg, phys_cfg, grid_cfg, sim_cfg))
    step_tail = (X, Y, static_shape, k_fft, dense_elastic_matrix)

    # Compile without executing (chunk 0 is recomputed in the loop below)
    chunk_step_fn.lower(state, *step_tail).compile()

    t0 = time.perf_counter()
    io_time = 0.0
    nan_detected = False
    num_chunks = sim_cfg.NT_total // sim_cfg.chunk_size
    print(
        f"Simulating {sim_cfg.NT_total} coupled steps on {platform}"
        f" across {num_chunks} chunks..."
    )

    profiling_enabled = args.profile
    base_profile_dir = args.profile_dir
    profile_interval = max(1, num_chunks // NUM_PROFILE_SNAPSHOTS)

    for chunk_idx in tqdm(range(num_chunks)):
        # determine if profiling is enabled for this chunk
        is_profiling_chunk = profiling_enabled and (chunk_idx % profile_interval == 0)

        if is_profiling_chunk:
            # Unique sub-dir per snapshot so TensorBoard separates them cleanly
            current_trace_dir = os.path.join(base_profile_dir, f"chunk_{chunk_idx:04d}")
            jax.profiler.start_trace(current_trace_dir)

        # Annotate step boundaries in the TensorBoard timeline
        with jax.profiler.StepTraceAnnotation("chunk", step_num=chunk_idx):
            state, history = chunk_step_fn(state, *step_tail)
            # Sync before the I/O timer: async dispatch would otherwise hide
            # the wait-for-compute inside the first np.asarray of the history
            # and pollute the solver-vs-I/O attribution
            jax.block_until_ready(state)

        t_io = time.perf_counter()
        recorder.record_scalars(history)

        if (chunk_idx % sim_cfg.grid_save_interval == 0) or (
            chunk_idx == num_chunks - 1
        ):
            recorder.record_grids(p_snap=state.p, h_snap=state.h)
        io_time += time.perf_counter() - t_io

        # Stop tracing immediately after the chunk is done
        if is_profiling_chunk:
            jax.profiler.stop_trace()

        # Check for early exit (NaN or rebound) — one device sync per chunk
        is_inertial = phys_cfg.scheme == IntegrationScheme.INERTIAL
        if bool(jnp.isnan(state.D)):
            print(f"\nNaN detected at t={state.t:.3f}; stopping the run.")
            nan_detected = True
            break

        rebound = bool((state.V > 0) & (state.D > 1.0)) if is_inertial else False
        if rebound:
            restitution_coefficient = float(state.V)
            print(
                f"\nRebound detected early at t={state.t:.3f}, "
                f"restitution coefficient: {restitution_coefficient:.3f}"
            )
            break

    t_io = time.perf_counter()
    recorder.finalize()
    io_time += time.perf_counter() - t_io

    total_time = time.perf_counter() - t0
    print(
        f"Physics engine execution completed in {total_time:.3f} seconds "
        f"(recorder I/O: {io_time:.3f} seconds)."
    )

    if nan_detected:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
