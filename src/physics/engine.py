import jax
import jax.numpy as jnp

from config import (
    GridConfig,
    IntegrationScheme,
    PatternConfig,
    PhysicsConfig,
    SimulationConfig,
)
from src.physics.elasticity import compute_deformation
from src.physics.lubrication import compute_tangential_forces
from src.physics.shapes import compute_dynamic_shape
from src.solvers.linear import (
    build_dense_elastic_matrix,
    build_elastic_kernel_hierarchy,
    get_multigrid_levels,
    solve_pressure,
)
from src.state import ChunkHistory


def compute_scheme_velocity(
    scheme: IntegrationScheme,
    prev_V,
    Force,
    phys_cfg: PhysicsConfig,
    dt: float,
    solver_v=None,
):
    """Velocity update per integration scheme; LOAD_CONTROL takes the solver's V."""
    if scheme == IntegrationScheme.LOAD_CONTROL:
        return solver_v
    elif scheme == IntegrationScheme.INERTIAL:
        net_force = Force - phys_cfg.target_load
        return prev_V + (net_force / phys_cfg.mass) * dt
    elif scheme == IntegrationScheme.PRESCRIBED_KINEMATICS:
        return phys_cfg.prescribed_v
    else:
        raise ValueError(f"Unknown integration scheme: {scheme}")


def make_chunk_step(
    X,
    Y,
    static_shape,
    pattern_cfg: PatternConfig,
    k_fft,
    phys_cfg: PhysicsConfig,
    grid_cfg: GridConfig,
    sim_cfg: SimulationConfig,
    k_fft_hierarchy=None,
    dense_elastic_matrix=None,
):
    # Hoist step-invariant preconditioner data to closure-creation time so it
    # is embedded in the chunk-loop program once instead of per solve call.
    if k_fft_hierarchy is None or dense_elastic_matrix is None:
        multigrid_levels = get_multigrid_levels(grid_cfg)
        if k_fft_hierarchy is None:
            k_fft_hierarchy = build_elastic_kernel_hierarchy(
                k_fft, grid_cfg, multigrid_levels
            )
        if dense_elastic_matrix is None:
            n_coarsest = grid_cfg.N // (2 ** (multigrid_levels - 1))
            dense_elastic_matrix = build_dense_elastic_matrix(
                k_fft_hierarchy[-1], n_coarsest
            )

    @jax.checkpoint
    def chunk_inner_step(carry, _):
        state = carry

        current_rigid_shape = compute_dynamic_shape(
            X, Y, static_shape, state.x_shift, pattern_cfg
        )

        # =================================================================
        # PASS 1: Base Solve (Predictor if PC=True, Final Solve if PC=False)
        # =================================================================
        p_guess, v_guess, res_guess = solve_pressure(
            p_guess=state.p,
            w_old=state.w,
            h_old=state.h,
            h_eval=state.h,  # Explicit conductivity
            v_guess=state.V,
            k_fft=k_fft,
            dt=sim_cfg.dt,
            dx=grid_cfg.dx,
            stokes=phys_cfg.stokes,
            cfg=phys_cfg,
            grid_cfg=grid_cfg,
            tol=sim_cfg.tolerance,
            maxiter=sim_cfg.max_iter,
            target_load=phys_cfg.target_load,
            use_cavitation=sim_cfg.use_cavitation,
            k_fft_hierarchy=k_fft_hierarchy,
            dense_elastic_matrix=dense_elastic_matrix,
        )

        # =================================================================
        # PASS 2: Optional Corrector Step (Static trace-time branch)
        # =================================================================
        if sim_cfg.use_pc:
            # Intermediate Geometry Update
            w_guess_val = compute_deformation(p_guess, k_fft)
            v_inter = compute_scheme_velocity(
                phys_cfg.scheme,
                state.V,
                jnp.sum(p_guess) * grid_cfg.dx**2,
                phys_cfg,
                sim_cfg.dt,
                solver_v=v_guess,
            )

            d_guess = state.D + v_inter * sim_cfg.dt
            h_guess = d_guess + current_rigid_shape + w_guess_val

            # averaging the old and new geometry for the corrector step
            h_eval_avg = (state.h + h_guess) / 2.0

            # Corrector Solve
            p_final, v_final, final_residual = solve_pressure(
                p_guess=p_guess,  # Hot-start from Pass 1
                w_old=state.w,
                h_old=state.h,
                h_eval=h_eval_avg,  # Averaged conductivity
                v_guess=v_inter,
                k_fft=k_fft,
                dt=sim_cfg.dt,
                dx=grid_cfg.dx,
                stokes=phys_cfg.stokes,
                cfg=phys_cfg,
                grid_cfg=grid_cfg,
                tol=sim_cfg.tolerance,
                maxiter=sim_cfg.max_iter,
                target_load=phys_cfg.target_load,
                use_cavitation=sim_cfg.use_cavitation,
                k_fft_hierarchy=k_fft_hierarchy,
                dense_elastic_matrix=dense_elastic_matrix,
            )

        else:
            # Bypass corrector
            p_final = p_guess
            v_final = v_guess
            final_residual = res_guess

        # =================================================================
        # FINAL KINEMATIC UPDATE
        # =================================================================
        w_new = compute_deformation(p_final, k_fft)
        Force = jnp.sum(p_final) * grid_cfg.dx**2
        v_new = compute_scheme_velocity(
            phys_cfg.scheme, state.V, Force, phys_cfg, sim_cfg.dt, solver_v=v_final
        )

        d_new = state.D + v_new * sim_cfg.dt
        h_new = d_new + current_rigid_shape + w_new
        x_shift_new = state.x_shift + 2.0 * phys_cfg.beta_sliding * sim_cfg.dt

        mid = grid_cfg.N // 2
        hc = h_new[mid, mid]
        hmin = jnp.min(h_new)

        Fx, Fy = compute_tangential_forces(
            p_final,
            state.h,
            grid_cfg.dx,
            phys_cfg.stokes,
            beta_x=phys_cfg.beta_sliding,
            beta_y=0.0,
        )

        history = ChunkHistory(
            D=state.D,
            V=v_new,
            Fx=Fx,
            Fy=Fy,
            residual=final_residual,
            t=state.t + sim_cfg.dt,
            Force=Force,
            hc=hc,
            hmin=hmin,
            x_shift=x_shift_new,
        )

        state_next = state.replace(
            p=p_final,
            w=w_new,
            h=h_new,
            D=d_new,
            V=v_new,
            t=state.t + sim_cfg.dt,
            step=state.step + 1,
            Fx=Fx,
            Fy=Fy,
            residual=final_residual,
            x_shift=x_shift_new,
        )
        return state_next, history

    def scan_fn(state):
        return jax.lax.scan(chunk_inner_step, state, None, length=sim_cfg.chunk_size)

    return scan_fn
