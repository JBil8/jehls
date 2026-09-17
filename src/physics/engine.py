from typing import NamedTuple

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
from src.solvers.linear import solve_pressure


class ChunkHistory(NamedTuple):
    """Per-step diagnostics; lax.scan stacks each field along axis 0."""

    D: jax.Array
    V: jax.Array
    Fx: jax.Array
    Fy: jax.Array
    residual: jax.Array
    t: jax.Array
    Force: jax.Array
    hc: jax.Array
    hmin: jax.Array
    x_shift: jax.Array


def compute_scheme_velocity(
    scheme: IntegrationScheme,
    prev_V,
    Force,
    phys_cfg: PhysicsConfig,
    dt: float,
    solver_V=None,
):
    """Velocity update per integration scheme; LOAD_CONTROL takes the solver's V."""
    if scheme == IntegrationScheme.LOAD_CONTROL:
        return solver_V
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
    K_fft,
    phys_cfg: PhysicsConfig,
    grid: GridConfig,
    sim_cfg: SimulationConfig,
):

    @jax.checkpoint
    def chunk_inner_step(carry, _):
        state = carry

        current_rigid_shape = compute_dynamic_shape(
            X, Y, static_shape, state.x_shift, pattern_cfg
        )

        # =================================================================
        # PASS 1: Base Solve (Predictor if PC=True, Final Solve if PC=False)
        # =================================================================
        p_guess, V_guess, res_guess = solve_pressure(
            p_guess=state.p,
            w_old=state.w,
            h_old=state.h,
            h_eval=state.h,  # Explicit conductivity
            V_guess=state.V,
            K_fft=K_fft,
            dt=sim_cfg.dt,
            dx=grid.dx,
            stokes=phys_cfg.stokes,
            cfg=phys_cfg,
            grid_cfg=grid,
            tol=sim_cfg.tolerance,
            maxiter=sim_cfg.max_iter,
            target_load=phys_cfg.target_load,
            use_cavitation=sim_cfg.use_cavitation,
        )

        # =================================================================
        # PASS 2: Optional Corrector Step (Static trace-time branch)
        # =================================================================
        if sim_cfg.use_pc:
            # Intermediate Geometry Update
            w_guess_val = compute_deformation(p_guess, K_fft)
            V_inter = compute_scheme_velocity(
                phys_cfg.scheme,
                state.V,
                jnp.sum(p_guess) * grid.dx**2,
                phys_cfg,
                sim_cfg.dt,
                solver_V=V_guess,
            )

            D_guess = state.D + V_inter * sim_cfg.dt
            h_guess = D_guess + current_rigid_shape + w_guess_val

            # averaging the old and new geometry for the corrector step
            h_eval_avg = (state.h + h_guess) / 2.0

            # Corrector Solve
            p_final, V_final, final_residual = solve_pressure(
                p_guess=p_guess,  # Hot-start from Pass 1
                w_old=state.w,
                h_old=state.h,
                h_eval=h_eval_avg,  # Averaged conductivity
                V_guess=V_inter,
                K_fft=K_fft,
                dt=sim_cfg.dt,
                dx=grid.dx,
                stokes=phys_cfg.stokes,
                cfg=phys_cfg,
                grid_cfg=grid,
                tol=sim_cfg.tolerance,
                maxiter=sim_cfg.max_iter,
                target_load=phys_cfg.target_load,
                use_cavitation=sim_cfg.use_cavitation,
            )

        else:
            # Bypass corrector
            p_final = p_guess
            V_final = V_guess
            final_residual = res_guess

        # =================================================================
        # FINAL KINEMATIC UPDATE
        # =================================================================
        w_new = compute_deformation(p_final, K_fft)
        Force = jnp.sum(p_final) * grid.dx**2
        V_new = compute_scheme_velocity(
            phys_cfg.scheme, state.V, Force, phys_cfg, sim_cfg.dt, solver_V=V_final
        )

        D_new = state.D + V_new * sim_cfg.dt
        h_new = D_new + current_rigid_shape + w_new
        x_shift_new = state.x_shift + 2.0 * phys_cfg.beta_sliding * sim_cfg.dt

        mid = grid.N // 2
        hc = h_new[mid, mid]
        hmin = jnp.min(h_new)

        Fx, Fy = compute_tangential_forces(
            p_final,
            state.h,
            grid.dx,
            phys_cfg.stokes,
            beta_x=phys_cfg.beta_sliding,
            beta_y=0.0,
        )

        history = ChunkHistory(
            D=state.D,
            V=V_new,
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
            D=D_new,
            V=V_new,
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
