import math
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

from config import GridConfig, IntegrationScheme, PhysicsConfig
from src.constants import OMEGA_JACOBI, PTS_NEAR_CONTACT
from src.physics.elasticity import (
    boussinesq_cell_k0,
    compute_deformation,
    precompute_elastic_kernels,
)
from src.physics.lubrication import build_conductivity_hierarchy
from src.physics.residuals import apply_linear_operator, build_rhs


@jax.jit
def compute_jacobi_preconditioner(
    h_old: jnp.ndarray, dt: float, dx: float, stokes: float
) -> jnp.ndarray:
    K_00 = boussinesq_cell_k0(dx)
    reynolds_diag = dt * stokes * (4.0 * h_old**3) / (dx**2)
    return K_00 + reynolds_diag


@jax.jit
def apply_fluid_operator(p: jnp.ndarray, h3: jnp.ndarray, dx: float) -> jnp.ndarray:
    """Computes div(h^3 grad(p)) from cell-centered h^3.
    Uses second-order central differences with Dirichlet boundary conditions (p=0).
    Harmonic averaging is used to compute h^3 at the cell faces.
    """
    p_pad = jnp.pad(p, 1, mode="constant", constant_values=0.0)
    h3_pad = jnp.pad(h3, 1, mode="edge")

    h3_E = (h3_pad[1:-1, 2:] + h3_pad[1:-1, 1:-1]) / 2.0
    h3_W = (h3_pad[1:-1, 1:-1] + h3_pad[1:-1, :-2]) / 2.0
    h3_N = (h3_pad[2:, 1:-1] + h3_pad[1:-1, 1:-1]) / 2.0
    h3_S = (h3_pad[1:-1, 1:-1] + h3_pad[:-2, 1:-1]) / 2.0

    dp_E = (p_pad[1:-1, 2:] - p_pad[1:-1, 1:-1]) / dx
    dp_W = (p_pad[1:-1, 1:-1] - p_pad[1:-1, :-2]) / dx
    dp_N = (p_pad[2:, 1:-1] - p_pad[1:-1, 1:-1]) / dx
    dp_S = (p_pad[1:-1, 1:-1] - p_pad[:-2, 1:-1]) / dx

    return (h3_E * dp_E - h3_W * dp_W + h3_N * dp_N - h3_S * dp_S) / dx


@jax.jit
def restrict_residual(r: jnp.ndarray) -> jnp.ndarray:
    """4-to-1 arithmetic averaging for the residual."""
    N, M = r.shape
    return r.reshape(N // 2, 2, M // 2, 2).mean(axis=(1, 3))


@jax.jit
def prolongate_correction(e_coarse: jnp.ndarray) -> jnp.ndarray:
    """
    Piecewise constant prolongation.
    This is the exact geometric adjoint to the 2x2 block-averaging restriction,
    ensuring the multigrid operator remains perfectly symmetric.
    """
    # Duplicate each coarse cell into its 4 constituent fine cells
    return jnp.repeat(jnp.repeat(e_coarse, 2, axis=0), 2, axis=1)


def jacobi_smooth(
    e: jnp.ndarray,
    r: jnp.ndarray,
    h3: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
    K_00: float,
    k_fft: jnp.ndarray,  # Bring the true kernel back
    iterations: int = 2,
) -> jnp.ndarray:
    """Stationary weighted Jacobi smoother using EXACT elastic residual."""
    D = K_00 + dt * stokes * (4.0 * h3) / (dx**2)
    omega = OMEGA_JACOBI

    def body_fun(i, e_val):
        fluid_div = apply_fluid_operator(e_val, h3, dx)
        elastic_def = compute_deformation(e_val, k_fft)

        # The exact operator is mandatory to prevent low-frequency divergence
        A_e = elastic_def - dt * stokes * fluid_div
        return e_val + omega * (r - A_e) / D

    return jax.lax.fori_loop(0, iterations, body_fun, e)


@jax.named_scope("v_cycle")
def v_cycle(
    r: jnp.ndarray,
    h3_hierarchy: tuple,
    k_fft_hierarchy: tuple,
    dense_elastic_matrix: jnp.ndarray,
    dt: float,
    dx_fine: float,
    stokes: float,
    level: int = 0,
    max_levels: int = 4,
) -> jnp.ndarray:

    dx_l = dx_fine * (2**level)
    h3_l = h3_hierarchy[level]
    k_fft_l = k_fft_hierarchy[level]
    K_00_l = boussinesq_cell_k0(dx_l)

    if level == max_levels - 1:
        N_c = r.shape[0]
        N_sq = N_c * N_c

        # Re-assemble only the cheap fluid matrix using the updated h3_l
        def apply_fluid_flat(p_flat):
            p_2d = p_flat.reshape((N_c, N_c))
            div = apply_fluid_operator(p_2d, h3_l, dx_l)
            return (-dt * stokes * div).flatten()

        # vmap over identity constructs the transposed Jacobian. .T recovers it.
        dense_fluid_matrix = jax.vmap(apply_fluid_flat)(jnp.eye(N_sq)).T

        A_dense = dense_elastic_matrix + dense_fluid_matrix

        # Dense direct solve for the exact coarse correction
        e_flat = jax.scipy.linalg.solve(A_dense, r.flatten())
        return e_flat.reshape((N_c, N_c))

    # Pre-smooth
    e = jacobi_smooth(
        jnp.zeros_like(r), r, h3_l, dt, dx_l, stokes, K_00_l, k_fft_l, iterations=2
    )

    # Exact residual computation
    fluid_div = apply_fluid_operator(e, h3_l, dx_l)
    elastic_def = compute_deformation(e, k_fft_l)
    A_e = elastic_def - dt * stokes * fluid_div
    res_l = r - A_e

    # Restrict, Recurse, Prolongate
    res_coarse = restrict_residual(res_l)
    e_coarse = v_cycle(
        res_coarse,
        h3_hierarchy,
        k_fft_hierarchy,
        dense_elastic_matrix,
        dt,
        dx_fine,
        stokes,
        level + 1,
        max_levels,
    )
    e_fine = prolongate_correction(e_coarse)

    # Post-smooth
    e = e + e_fine
    e = jacobi_smooth(e, r, h3_l, dt, dx_l, stokes, K_00_l, k_fft_l, iterations=2)

    return e


@jax.named_scope("solve_pressure")
@partial(jax.jit, static_argnames=["maxiter", "grid_cfg", "use_cavitation"])
def solve_pressure(
    p_guess: jnp.ndarray,
    w_old: jnp.ndarray,
    h_old: jnp.ndarray,
    h_eval: jnp.ndarray,
    v_guess: float,
    k_fft: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
    target_load: float,
    cfg: PhysicsConfig,
    grid_cfg: GridConfig,
    tol: float = 1e-6,
    maxiter: int = 500,
    use_cavitation: bool = False,
):

    if cfg.scheme == IntegrationScheme.LOAD_CONTROL and use_cavitation:
        raise ValueError(
            "Fatal: Cavitation (half-Sommerfeld) is mathematically incompatible "
            "with the algebraic pressure splitting used in LOAD_CONTROL."
        )

    N = p_guess.shape[0]

    def A_op(p):
        # The diffusion operator relies on the updated conductivity guess
        return apply_linear_operator(p, h_eval, k_fft, dt, dx, stokes)

    pts_near_contact = PTS_NEAR_CONTACT
    ideal_coarse_N = pts_near_contact * (grid_cfg.L / 2.0)
    target_coarse_N = 2 ** int(math.ceil(math.log2(ideal_coarse_N)))
    max_levels = max(1, int(math.log2(N)) - int(math.log2(target_coarse_N)) + 1)
    # The preconditioner must reflect the updated conductivity guess
    h3_hierarchy = build_conductivity_hierarchy(h_eval, levels=max_levels)

    k_fft_hierarchy = tuple(
        precompute_elastic_kernels(grid_cfg.N // (2**i), dx * (2**i))
        for i in range(max_levels)
    )

    # Build the dense elastic matrix for the coarsest grid exactly once
    N_coarsest = grid_cfg.N // (2 ** (max_levels - 1))
    N_sq = N_coarsest * N_coarsest
    k_fft_coarsest = k_fft_hierarchy[-1]

    def apply_elastic_flat(p_flat):
        p_2d = p_flat.reshape((N_coarsest, N_coarsest))
        return compute_deformation(p_2d, k_fft_coarsest).flatten()

    dense_elastic_matrix = jax.vmap(apply_elastic_flat)(jnp.eye(N_sq)).T

    def M_op(x):
        return v_cycle(
            x,
            h3_hierarchy,
            k_fft_hierarchy,
            dense_elastic_matrix,
            dt,
            dx,
            stokes,
            level=0,
            max_levels=max_levels,
        )

    solver_kwargs = dict(x0=p_guess, tol=tol, maxiter=maxiter, M=M_op)

    if cfg.scheme == IntegrationScheme.LOAD_CONTROL:
        # b0 and bV are explicit source terms; they MUST use h_old
        b0 = build_rhs(w_old, 0.0, dt, h_old=h_old, dx=dx, cfg=cfg)
        p0, _ = cg(A_op, b0, **solver_kwargs)

        bV = -dt * jnp.ones_like(h_old)
        pV, _ = cg(
            A_op, bV, x0=jnp.zeros_like(p_guess), tol=tol, maxiter=maxiter, M=M_op
        )

        load0 = jnp.sum(p0) * (dx * dx)
        loadV = jnp.sum(pV) * (dx * dx)

        v_new = (target_load - load0) / loadV
        p_new = p0 + v_new * pV

        b = build_rhs(w_old, v_new, dt, h_old=h_old, dx=dx, cfg=cfg)
        residual_vec = b - A_op(p_new)
        final_residual = jnp.linalg.norm(residual_vec) / (jnp.linalg.norm(b) + 1e-15)

    else:
        b = build_rhs(w_old, v_guess, dt, h_old=h_old, dx=dx, cfg=cfg)
        p_new, _ = cg(A_op, b, **solver_kwargs)
        v_new = v_guess

        residual_vec = b - A_op(p_new)
        final_residual = jnp.linalg.norm(residual_vec) / (jnp.linalg.norm(b) + 1e-15)

    if use_cavitation:
        p_new = jnp.maximum(p_new, 0.0)

    return p_new, v_new, final_residual
