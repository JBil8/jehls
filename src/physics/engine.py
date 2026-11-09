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
from src.solvers.linear import resolve_elastic_weight, solve_pressure
from src.state import ChunkHistory


def compute_scheme_velocity(
    scheme: IntegrationScheme,
    phys_cfg: PhysicsConfig,
    solver_v=None,
):
    """Velocity update per scheme; LOAD_CONTROL and INERTIAL take solver_v."""
    if scheme in (IntegrationScheme.LOAD_CONTROL, IntegrationScheme.INERTIAL):
        return solver_v
    elif scheme == IntegrationScheme.PRESCRIBED_KINEMATICS:
        return phys_cfg.prescribed_v
    else:
        raise ValueError(f"Unknown integration scheme: {scheme}")


def make_chunk_step(
    pattern_cfg: PatternConfig,
    phys_cfg: PhysicsConfig,
    grid_cfg: GridConfig,
    sim_cfg: SimulationConfig,
):
    """Factory for the jitted chunk loop.

    The returned callable takes the domain arrays (X, Y, static_shape, k_fft)
    and the step-invariant dense_elastic_matrix preconditioner as runtime
    arguments so they are passed by reference instead of being baked into
    the compiled program as constants, which would double-store them on
    device and inflate host-side lowering.
    """

    # Smoother K_00 weight resolved once from the config (None = adaptive
    # law in the fine-grid N); direct solve_pressure callers keep 1.0.
    k00_weight = resolve_elastic_weight(sim_cfg.elastic_weight_factor, grid_cfg.N)

    # Haar detail-split smoother/operator (preconditioner-only); resolved
    # once so it enters solve_pressure as a static flag.
    haar_split = sim_cfg.haar_split

    # Per-solve regime dispatch (mutually exclusive with haar_split,
    # validated in solve_pressure); margin is a traced float.
    haar_auto = sim_cfg.haar_auto
    haar_margin = sim_cfg.haar_margin

    def scan_fn(state, X, Y, static_shape, k_fft, dense_elastic_matrix):

        @jax.checkpoint
        def chunk_inner_step(carry, _):
            state = carry

            # Advance-then-stamp: the gap written at t + dt must carry the
            # topography at the end-of-step shift, and the pressure RHS must
            # pay for the exact shape increment within the step (otherwise
            # the stored gap lags the geometry by one shift increment and
            # the discrete Reynolds balance is violated by delta_s).
            x_shift_new = state.x_shift + 2.0 * phys_cfg.beta_sliding * sim_cfg.dt
            shape_start = compute_dynamic_shape(
                X, Y, static_shape, state.x_shift, pattern_cfg
            )
            shape_end = compute_dynamic_shape(
                X, Y, static_shape, x_shift_new, pattern_cfg
            )
            delta_s = shape_end - shape_start

            p_new, v_sol, final_residual, p_sq_new, n_iters, conv_flag = solve_pressure(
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
                dense_elastic_matrix=dense_elastic_matrix,
                pV_guess=state.p_sq,
                count_iterations=sim_cfg.count_iterations,
                batch_solves=sim_cfg.batch_solves,
                delta_s=delta_s,
                k00_weight=k00_weight,
                haar_split=haar_split,
                haar_auto=haar_auto,
                haar_margin=haar_margin,
            )

            # =================================================================
            # FINAL KINEMATIC UPDATE
            # =================================================================
            w_new = compute_deformation(p_new, k_fft)
            Force = jnp.sum(p_new) * grid_cfg.dx**2
            v_new = compute_scheme_velocity(phys_cfg.scheme, phys_cfg, solver_v=v_sol)

            d_new = state.D + v_new * sim_cfg.dt
            h_new = d_new + shape_end + w_new

            mid = grid_cfg.N // 2
            hc = h_new[mid, mid]
            hmin = jnp.min(h_new)

            Fx, Fy = compute_tangential_forces(
                p_new,
                state.h,
                grid_cfg.dx,
                phys_cfg.stokes,
                beta_x=phys_cfg.beta_sliding,
                beta_y=0.0,
            )

            n_iter_p0, n_iter_pV = n_iters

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
                n_iter_p0=n_iter_p0,
                n_iter_pV=n_iter_pV,
                converged=conv_flag,
            )

            state_next = state.replace(
                p=p_new,
                p_sq=p_sq_new,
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

        return jax.lax.scan(chunk_inner_step, state, None, length=sim_cfg.chunk_size)

    return scan_fn
