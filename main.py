import os
import time
from dataclasses import replace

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
from src.physics.elasticity import compute_deformation, precompute_elastic_kernels
from src.physics.engine import make_chunk_step
from src.physics.initialization import get_initialization_arrays
from src.physics.shapes import (
    apply_fractal_roughness,
    compute_dynamic_shape,
    generate_base_shape,
)
from src.solvers.linear import solve_pressure
from src.state import create_initial_state
from src.utils.cli import build_config, get_parser, setup_run_env
from src.utils.io import StateRecorder

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_debug_nans", True)


def main():
    print(f"Running on Device: {jax.devices()}")

    # ----------------- CONFIGURATION -----------------
    parser = get_parser()
    args = parser.parse_args()

    run_dir = setup_run_env(args)

    # redirect stdout and stderr to files in the run directory
    out_fd = os.open(
        os.path.join(run_dir, "run.out"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    )
    err_fd = os.open(
        os.path.join(run_dir, "run.err"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    )
    os.dup2(out_fd, 1)
    os.dup2(err_fd, 2)

    grid_cfg = build_config(args, GridConfig)
    phys_cfg = build_config(args, PhysicsConfig)
    shape_cfg = build_config(args, ShapeConfig)
    pattern_cfg = build_config(args, PatternConfig)
    sim_cfg = build_config(args, SimulationConfig)

    # ----------------- SETUP -----------------
    x = (
        jnp.linspace(-grid_cfg.L / 2, grid_cfg.L / 2, grid_cfg.N, endpoint=False)
        + grid_cfg.dx / 2
    )
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    base_shape = generate_base_shape(X, Y, shape_cfg)
    key = jax.random.PRNGKey(sim_cfg.seed)
    static_shape = apply_fractal_roughness(base_shape, X, Y, shape_cfg, key)
    K_fft = precompute_elastic_kernels(grid_cfg.N, grid_cfg.dx)

    Time_ini, Beta_ini, Load_ini, D_ini, V_ini, X_shift_ini = get_initialization_arrays(
        sim_cfg, phys_cfg, shape_cfg
    )
    state = create_initial_state(
        grid_cfg, static_shape, D_init=D_ini[0], V_init=V_ini[0], t_init=Time_ini[0]
    )

    # Initialize the direct-to-disk recorder
    h5_path = os.path.join(run_dir, "data.h5")
    recorder = StateRecorder(
        filename=h5_path,
        grid_cfg=grid_cfg,
        phys_cfg=phys_cfg,
        shape_cfg=shape_cfg,
        pattern_cfg=pattern_cfg,
        sim_cfg=sim_cfg,
    )

    # ----------------- INITIALIZATION PHASE -----------------
    print(f"Executing {sim_cfg.scenario} initialization phase...")
    for i in range(sim_cfg.NT_ini):
        current_rigid_shape = compute_dynamic_shape(
            X, Y, static_shape, X_shift_ini[i], pattern_cfg
        )

        current_load = (
            float(Load_ini[i + 1])
            if phys_cfg.scheme == IntegrationScheme.LOAD_CONTROL
            else phys_cfg.target_load
        )

        current_beta = float(Beta_ini[i + 1])
        current_cfg = replace(phys_cfg, beta_sliding=current_beta)

        p_new, V_sol, _ = solve_pressure(
            p_guess=state.p,
            w_old=state.w,
            h_old=state.h,
            h_eval=state.h,
            V_guess=state.V,
            K_fft=K_fft,
            dt=sim_cfg.dt,
            dx=grid_cfg.dx,
            stokes=phys_cfg.stokes,
            target_load=current_load,
            cfg=current_cfg,
            grid_cfg=grid_cfg,
            tol=sim_cfg.tolerance,
            maxiter=sim_cfg.max_iter,
            use_cavitation=getattr(sim_cfg, "use_cavitation", False),
        )
        if getattr(sim_cfg, "use_cavitation", False):
            p_new = jnp.maximum(p_new, 0.0)  # Cavitation

        w_new = compute_deformation(p_new, K_fft)

        is_load_control = phys_cfg.scheme == IntegrationScheme.LOAD_CONTROL
        current_V = V_sol if is_load_control else V_ini[i + 1]
        current_D = (
            (state.D + current_V * sim_cfg.dt) if is_load_control else D_ini[i + 1]
        )

        h_new = current_D + current_rigid_shape + w_new

        state = state.replace(
            p=p_new,
            w=w_new,
            h=h_new,
            D=current_D,
            V=current_V,
            t=state.t + sim_cfg.dt,
            step=state.step + 1,
            x_shift=X_shift_ini[i + 1],
        )

    # ----------------- MAIN SIMULATION LOOP -----------------
    print(f"Compiling {jax.devices()[0].platform} chunk loop...")
    chunk_step_fn = jax.jit(
        make_chunk_step(
            X, Y, static_shape, pattern_cfg, K_fft, phys_cfg, grid_cfg, sim_cfg
        )
    )

    warmup_state, _ = chunk_step_fn(state)
    jax.block_until_ready(warmup_state)

    t0 = time.perf_counter()
    num_chunks = sim_cfg.NT_total // sim_cfg.chunk_size
    print(
        f"Simulating {sim_cfg.NT_total} coupled steps on {jax.devices()[0].platform} across {num_chunks} chunks..."
    )

    profiling_enabled = args.profile
    base_profile_dir = getattr(args, "profile_dir", os.path.join(run_dir, "tb_profile"))
    num_snapshots = 10
    profile_interval = max(1, num_chunks // num_snapshots)

    for chunk_idx in tqdm(range(num_chunks)):
        # determine if profiling is enabled for this chunk
        is_profiling_chunk = profiling_enabled and (chunk_idx % profile_interval == 0)

        if is_profiling_chunk:
            # Create a unique sub-directory for this snapshot so TensorBoard separates them cleanly
            current_trace_dir = os.path.join(base_profile_dir, f"chunk_{chunk_idx:04d}")
            jax.profiler.start_trace(current_trace_dir)

        # Annotate step boundaries in the TensorBoard timeline
        with jax.profiler.StepTraceAnnotation("chunk", step_num=chunk_idx):
            state, history = chunk_step_fn(state)

            if is_profiling_chunk:
                # Force CPU-GPU sync to accurately frame the step duration in the profiler
                jax.block_until_ready(state)

        (
            D_history,
            V_history,
            Fx_history,
            Fy_history,
            res_history,
            t_history,
            Force_history,
            hc_history,
            hmin_history,
            x_shift_history,
        ) = history

        recorder.record_scalars(
            t_history,
            D_history,
            V_history,
            Force_history,
            Fx_history,
            Fy_history,
            hc_history,
            hmin_history,
            res_history,
            x_shift_history,
        )

        if (chunk_idx % sim_cfg.grid_save_interval == 0) or (
            chunk_idx == num_chunks - 1
        ):
            recorder.record_grids(p_snap=state.p, h_snap=state.h)

        # Stop tracing immediately after the chunk is done
        if is_profiling_chunk:
            jax.profiler.stop_trace()

        # Check for early exit (e.g., rebound)
        if (
            phys_cfg.scheme == IntegrationScheme.INERTIAL
            and float(state.V) > 0
            and float(state.D) > 1.0
        ) or jnp.isnan(state.D):
            restitution_coefficient = float(state.V)

            print(
                f"\nRebound detected early at t={state.t:.3f}, restitution coefficient: {restitution_coefficient:.3f}"
            )
            break

    print(
        f"Physics engine execution completed in {time.perf_counter() - t0:.3f} seconds."
    )


if __name__ == "__main__":
    main()
