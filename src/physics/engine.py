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
            X, Y, state.t, static_shape, phys_cfg.beta_sliding, pattern_cfg
        )

        p_new, V_sol, final_residual = solve_pressure(
            p_guess=state.p,
            w_old=state.w,
            h_old=state.h,
            V_guess=state.V,
            K_fft=K_fft,
            dt=sim_cfg.dt,
            dx=grid.dx,
            stokes=phys_cfg.stokes,
            E_star=phys_cfg.E_star,
            cfg=phys_cfg,
            tol=sim_cfg.tolerance,
            maxiter=sim_cfg.max_iter,
            target_load=phys_cfg.target_load,
        )

        # # Cavitation
        # p_new = jnp.maximum(p_new, 0.0)

        w_new = compute_deformation(p_new, K_fft, phys_cfg.E_star)

        Force = jnp.sum(p_new) * grid.dx**2

        # Velocity and Position integration
        if phys_cfg.scheme == IntegrationScheme.LOAD_CONTROL:
            V_new = V_sol
        elif phys_cfg.scheme == IntegrationScheme.INERTIAL:
            net_force = Force - phys_cfg.target_load
            V_new = state.V + (net_force / phys_cfg.mass) * sim_cfg.dt
        elif phys_cfg.scheme == IntegrationScheme.PRESCRIBED_KINEMATICS:
            V_new = (
                state.V
            )  # Remains constant at initialization value, need to improve this

        D_new = state.D + V_new * sim_cfg.dt
        h_new = D_new + current_rigid_shape + w_new

        mid = grid.N // 2
        hc = h_new[mid, mid]
        hmin = jnp.min(h_new)
        Fx, Fy = compute_tangential_forces(
            p_new, state.h, grid.dx, beta_x=phys_cfg.beta_sliding, beta_y=0.0
        )

        history = (
            state.D,
            V_new,
            Fx,
            Fy,
            final_residual,
            state.t + sim_cfg.dt,
            Force,
            hc,
            hmin,
        )

        state_next = state.replace(
            p=p_new,
            w=w_new,
            h=h_new,
            D=D_new,
            V=V_new,
            t=state.t + sim_cfg.dt,
            step=state.step + 1,
            Fx=Fx,
            Fy=Fy,
            residual=final_residual,
        )
        return state_next, history

    def scan_fn(state):
        return jax.lax.scan(chunk_inner_step, state, None, length=sim_cfg.chunk_size)

    return scan_fn
