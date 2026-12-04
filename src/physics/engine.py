"""Chunked time-stepping loop.

:func:`make_chunk_step` returns the ``lax.scan`` body jitted by ``main.py``:
it evaluates the sliding geometry at the end-of-step shift, solves the
coupled pressure system for the step, applies the kinematic update and stacks
the per-step diagnostics into :class:`~src.state.ChunkHistory`.

Step-invariant arrays (``X``, ``Y``, ``k_fft``, the dense elastic matrix)
stay runtime arguments so they are passed by reference instead of being baked
into the compiled program as constants.
"""

import jax
import jax.numpy as jnp

from config import (
    GridConfig,
    IntegrationScheme,
    PatternConfig,
    PhysicsConfig,
    SimulationConfig,
)
from src.geometry import compute_dynamic_shape
from src.physics.elasticity import compute_deformation
from src.physics.lubrication import compute_tangential_forces
from src.solvers.linear import solve_pressure
from src.state import ChunkHistory


def compute_scheme_velocity(
    scheme: IntegrationScheme,
    phys_cfg: PhysicsConfig,
    solver_v: float | jax.Array | None = None,
) -> float | jax.Array:
    """Velocity update per integration scheme.

    Args:
        scheme: Integration scheme.
        phys_cfg: Physics configuration (used by the prescribed scheme).
        solver_v: Velocity returned by the pressure solve; required by the
            load-control and inertial schemes.

    Returns:
        The velocity for the next step.

    Raises:
        ValueError: If ``solver_v`` is missing for a scheme that needs it, or
            the scheme is unknown.
    """
    if scheme in (IntegrationScheme.LOAD_CONTROL, IntegrationScheme.INERTIAL):
        if solver_v is None:
            raise ValueError(
                f"{scheme} requires solver_v (velocity from the pressure solve)"
            )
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

    Returns a callable ``scan_fn(state, X, Y, static_shape, k_fft,
    dense_elastic_matrix)`` that runs ``sim_cfg.chunk_size`` steps and returns
    ``(state, history)``.

    The domain arrays and the step-invariant dense elastic matrix are runtime
    arguments so they are passed by reference instead of being baked into the
    compiled program as constants, which would double-store them on device
    and inflate host-side lowering.

    Args:
        pattern_cfg: Pattern configuration for the sliding/Eulerian topography.
        phys_cfg: Physics configuration.
        grid_cfg: Grid configuration.
        sim_cfg: Simulation configuration (chunk length, time step, solver
            tolerances, diagnostics flags).

    Returns:
        The chunk-scan callable.
    """

    # Per-solve regime dispatch threshold (traced float: changing it does
    # not recompile the chunk program).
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
