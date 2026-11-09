import math
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

from config import GridConfig, IntegrationScheme, PhysicsConfig
from src.constants import OMEGAS_CHEB_M3, OMEGAS_SRJ_M3
from src.physics.elasticity import (
    boussinesq_cell_k0,
    boussinesq_detail_k,
    compute_deformation,
    precompute_elastic_kernels,
)
from src.physics.lubrication import (
    build_conductivity_hierarchy,
    compute_face_conductivities,
    compute_face_conductivities_from_h,
    reynolds_divergence_from_h,
    reynolds_divergence_from_h3,
)
from src.physics.residuals import apply_linear_operator, build_rhs
from src.solvers.krylov_diagnostics import cg_diagnostic


@jax.jit
def apply_fluid_operator(p: jnp.ndarray, h3: jnp.ndarray, dx: float) -> jnp.ndarray:
    """Exact match to reynolds_divergence: harmonic face conductivities
    and p_ghost = -p_interior."""
    return reynolds_divergence_from_h3(p, h3, dx)


@jax.jit
def compute_fluid_diagonal_from_faces(
    h3_E: jnp.ndarray,
    h3_W: jnp.ndarray,
    h3_N: jnp.ndarray,
    h3_S: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
) -> jnp.ndarray:
    """Exact diagonal of -dt * stokes * div(h^3 grad(p)) from precomputed faces.
    At boundary faces, (p_interior - p_ghost)/dx = 2*p_interior/dx doubles
    the face weight.
    """
    c = dt * stokes / (dx**2)

    w_E = jnp.ones_like(h3_E).at[-1, :].set(2.0)
    w_W = jnp.ones_like(h3_W).at[0, :].set(2.0)
    w_N = jnp.ones_like(h3_N).at[:, -1].set(2.0)
    w_S = jnp.ones_like(h3_S).at[:, 0].set(2.0)

    return c * (w_E * h3_E + w_W * h3_W + w_N * h3_N + w_S * h3_S)


@jax.jit
def compute_fluid_diagonal_from_h(
    h: jnp.ndarray, dt: float, dx: float, stokes: float
) -> jnp.ndarray:
    """Exact fluid-operator diagonal from the cell-centered gap h."""
    h3_E, h3_W, h3_N, h3_S = compute_face_conductivities_from_h(h)
    return compute_fluid_diagonal_from_faces(h3_E, h3_W, h3_N, h3_S, dt, dx, stokes)


@jax.jit
def compute_fluid_diagonal(
    h3: jnp.ndarray, dt: float, dx: float, stokes: float
) -> jnp.ndarray:
    """Exact diagonal of -dt * stokes * div(h^3 grad(p)) with p_ghost = -p_interior.
    At boundary faces, (p_interior - p_ghost)/dx = 2*p_interior/dx doubles
    the face weight.
    """
    h3_E, h3_W, h3_N, h3_S = compute_face_conductivities(h3)
    return compute_fluid_diagonal_from_faces(h3_E, h3_W, h3_N, h3_S, dt, dx, stokes)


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
    h: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
    K_00: float,
    omegas: jnp.ndarray,
    haar: bool = False,
    e_block: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Stationary weighted Jacobi smoother using diagonal elasticity (K_00)
    and the exact fluid operator.

    The padded, extrapolated gap ``h_pad`` is loop-invariant and built once
    per call; each sweep computes the harmonic face conductivities,
    gradients and divergence as one fused elementwise chain reading ``h_pad``
    and ``e``. Memory-traffic-equivalent to the baseline smoother on GPU --
    materializing precomputed face arrays here would defeat kernel fusion.

    ``haar=True`` activates the Haar detail-split variant (D-orthogonal
    detail smoother, theta = 0): the elastic term acts only on the 2x2-block
    detail (a block-mean pressure has non-zero net force and a long-range
    1/r deflection field, so its elastic response is NOT local and belongs
    on the coarser level), and the step is scaled by the per-block
    D-orthogonal detail inverse

        W g = D^-1 ( g - P ( R(D^-1 g) / R(D^-1) ) ),

    where D^-1 is hoisted per call. Properties (exact for any gap profile):
    R(W g) = 0 -- updates never touch the 2x2 block means, so the coarse
    correction e_fine passed via ``e_block`` survives every sweep; W P = 0;
    D W = I - P w^T is symmetric PSD and D^(1/2) W D^(1/2) is a per-block
    orthogonal projector (eigenvalues {0, 1, 1, 1}), hence
    0 <= W <= D^-1 and lambda(W L~) <= lambda(D^-1 L~) <= 2 unconditionally.
    ``K_00`` is then the Haar detail stiffness ``boussinesq_detail_k(dx)``
    (self-influence minus edge-neighbor influence), not the plain
    self-influence.

    ``e_block`` is the loop-invariant 2x2 block mean of ``e`` (R(W g) = 0
    preserves it across sweeps): None in pre-smoothing (e starts at 0, so
    the block mean is identically zero and the elastic term uses e_val
    directly), ``e_fine`` in post-smoothing (the block mean is e_fine, so
    the elastic term uses e_val - e_fine).
    """
    h_pad = jnp.pad(h, 1, mode="constant")
    h_pad = h_pad.at[0, 1:-1].set(jnp.maximum(2.0 * h[0, :] - h[1, :], 0.5 * h[0, :]))
    h_pad = h_pad.at[-1, 1:-1].set(
        jnp.maximum(2.0 * h[-1, :] - h[-2, :], 0.5 * h[-1, :])
    )
    h_pad = h_pad.at[1:-1, 0].set(jnp.maximum(2.0 * h[:, 0] - h[:, 1], 0.5 * h[:, 0]))
    h_pad = h_pad.at[1:-1, -1].set(
        jnp.maximum(2.0 * h[:, -1] - h[:, -2], 0.5 * h[:, -1])
    )

    fluid_diag = compute_fluid_diagonal_from_h(h, dt, dx, stokes)
    inv_D = 1.0 / (K_00 + fluid_diag)

    # Loop-invariant coarse D^-1 (one restriction per call instead of per
    # sweep); R(D^-1) > 0 everywhere since K_00 > 0.
    if haar:
        inv_D_coarse = restrict_residual(inv_D)

    def body_fun(e_val, omega):
        h3_pad = h_pad**3
        h3_E = (2.0 * h3_pad[2:, 1:-1] * h3_pad[1:-1, 1:-1]) / (
            h3_pad[2:, 1:-1] + h3_pad[1:-1, 1:-1] + 1e-15
        )
        h3_W = (2.0 * h3_pad[:-2, 1:-1] * h3_pad[1:-1, 1:-1]) / (
            h3_pad[:-2, 1:-1] + h3_pad[1:-1, 1:-1] + 1e-15
        )
        h3_N = (2.0 * h3_pad[1:-1, 2:] * h3_pad[1:-1, 1:-1]) / (
            h3_pad[1:-1, 2:] + h3_pad[1:-1, 1:-1] + 1e-15
        )
        h3_S = (2.0 * h3_pad[1:-1, :-2] * h3_pad[1:-1, 1:-1]) / (
            h3_pad[1:-1, :-2] + h3_pad[1:-1, 1:-1] + 1e-15
        )

        p_pad = jnp.pad(e_val, 1, mode="constant", constant_values=0.0)
        p_pad = p_pad.at[0, 1:-1].set(-e_val[0, :])
        p_pad = p_pad.at[-1, 1:-1].set(-e_val[-1, :])
        p_pad = p_pad.at[1:-1, 0].set(-e_val[:, 0])
        p_pad = p_pad.at[1:-1, -1].set(-e_val[:, -1])

        dp_E = (p_pad[2:, 1:-1] - p_pad[1:-1, 1:-1]) / dx
        dp_W = (p_pad[1:-1, 1:-1] - p_pad[:-2, 1:-1]) / dx
        dp_N = (p_pad[1:-1, 2:] - p_pad[1:-1, 1:-1]) / dx
        dp_S = (p_pad[1:-1, 1:-1] - p_pad[1:-1, :-2]) / dx

        fluid_div = (h3_E * dp_E - h3_W * dp_W + h3_N * dp_N - h3_S * dp_S) / dx

        if haar:
            # R(W g) == 0 preserves the initial 2x2 block mean e_block across
            # sweeps, so the detail component is e_val - e_block throughout.
            e_detail = e_val if e_block is None else (e_val - e_block)
            A_e = K_00 * e_detail - dt * stokes * fluid_div
            g = r - A_e
            t = inv_D * g
            W_g = t - inv_D * prolongate_correction(restrict_residual(t) / inv_D_coarse)
            e_next = e_val + omega * W_g
        else:
            A_e = K_00 * e_val - dt * stokes * fluid_div
            e_next = e_val + omega * inv_D * (r - A_e)
        return e_next, None

    e_final, _ = jax.lax.scan(body_fun, e, omegas)
    return e_final


def get_multigrid_levels(grid_cfg: GridConfig) -> int:
    """Maintains a V-cycle depth of ~5 levels, hard-capped at Nc=128 to prevent OOM."""
    # Attempt to keep the coarse grid at N / 32
    ideal_coarse_N = grid_cfg.N // 32

    # Floor at 32, ceiling at 128 (2.14 GB Cholesky factor)
    target_coarse_N = min(max(ideal_coarse_N, 32), 128)

    # max(1, ...): grids below the 32 floor (N < 32) would otherwise yield
    # level 0 -> 2**(levels-1) = 0.5 in solve_pressure and unbounded
    # recursion in v_cycle.
    return max(1, int(math.log2(grid_cfg.N)) - int(math.log2(target_coarse_N)) + 1)


def adaptive_elastic_weight(n_fine: int) -> float:
    """Empirical smoother K_00 weight for smooth surfaces: 1.0 at N <= 256,
    growing by 0.5 per refinement octant beyond (nearly optimal in the
    smooth-contact regime; override via elastic_weight_factor for rough
    contacts or complex patterns)."""
    return max(1.0, 1.0 + 0.5 * math.log2(n_fine / 256.0))


def resolve_elastic_weight(elastic_weight_factor: float | None, n_fine: int) -> float:
    """Config value -> concrete smoother K_00 weight (None = adaptive)."""
    if elastic_weight_factor is None:
        return adaptive_elastic_weight(n_fine)
    return float(elastic_weight_factor)


def haar_auto_pred(
    h_eval: jnp.ndarray, dx: float, dt: float, stokes: float, margin: float
) -> jnp.ndarray:
    """Per-solve dispatch predicate: switch to the Haar detail-split
    preconditioner when the global harmonic mean of the gap is below
    ``margin * h*``.

    The harmonic mean of h^3 is dominated by the thinnest region (a localized
    contact pocket covering a small area fraction still drags it to ~h_min),
    so it cleanly separates the fluid-dominated bulk from the
    elasticity-dominated deep phase where the Haar split pays. ``h*`` uses
    the weight-1.0 K_00 self-influence (consistent with the legacy branch of
    the dispatch, which runs the pure K_00 diagonal). Traced scalar: both
    branches share one compiled program and ``jax.lax.cond`` selects at
    runtime.
    """
    h_harm = jnp.cbrt(1.0 / jnp.mean(1.0 / jnp.maximum(h_eval**3, 1e-30)))
    h_star = jnp.cbrt(boussinesq_cell_k0(dx) * dx**2 / (dt * stokes))
    return h_harm < margin * h_star


def build_elastic_kernel_hierarchy(
    k_fft: jnp.ndarray, grid_cfg: GridConfig, levels: int
) -> tuple:
    """FFT elastic kernels per multigrid level; level 0 reuses the fine kernel."""
    return (k_fft,) + tuple(
        precompute_elastic_kernels(grid_cfg.N // (2**i), grid_cfg.dx * (2**i))
        for i in range(1, levels)
    )


def build_dense_elastic_matrix(
    k_fft_coarsest: jnp.ndarray, n_coarsest: int
) -> jnp.ndarray:
    """Exact dense elastic operator on the coarsest grid (vmap-over-identity)."""

    def apply_elastic_flat(p_flat):
        p_2d = p_flat.reshape((n_coarsest, n_coarsest))
        return compute_deformation(p_2d, k_fft_coarsest).flatten()

    n_sq = n_coarsest * n_coarsest
    return jax.vmap(apply_elastic_flat)(jnp.eye(n_sq)).T


def build_dense_fluid_matrix(
    h3: jnp.ndarray, dx: float, dt: float, stokes: float
) -> jnp.ndarray:
    """Dense operator -dt*stokes*div(h^3 grad p) matching
    reynolds_divergence exactly."""
    n = h3.shape[0]
    h3_E, h3_W, h3_N, h3_S = compute_face_conductivities(h3)
    c = dt * stokes / (dx**2)

    # Diagonal includes the factor of 2 on boundary faces due to p_ghost = -p_interior
    diag = compute_fluid_diagonal(h3, dt, dx, stokes).ravel()

    e = jnp.arange(n * n)
    i, j = e // n, e % n
    A = jnp.zeros((n * n, n * n), dtype=h3.dtype)
    A = A.at[e, e].add(diag)
    # Axis 0 (i) is X (E = i+1, W = i-1); Axis 1 (j) is Y (N = j+1, S = j-1)
    A = A.at[e, jnp.minimum(e + n, n * n - 1)].add(-c * h3_E.ravel() * (i < n - 1))
    A = A.at[e, jnp.maximum(e - n, 0)].add(-c * h3_W.ravel() * (i > 0))
    A = A.at[e, jnp.minimum(e + 1, n * n - 1)].add(-c * h3_N.ravel() * (j < n - 1))
    A = A.at[e, jnp.maximum(e - 1, 0)].add(-c * h3_S.ravel() * (j > 0))
    return A


@jax.named_scope("v_cycle")
def v_cycle(
    r: jnp.ndarray,
    h_hierarchy: tuple,
    A_cho_mat: jnp.ndarray,  # Expect only the factorized array
    dt: float,
    dx_fine: float,
    stokes: float,
    level: int = 0,
    max_levels: int = 4,
    k00_weight: float = 1.0,
    haar: bool = False,
    k_el: tuple | None = None,
) -> jnp.ndarray:
    """Geometric-MG V-cycle. ``k00_weight`` scales the smoother's elastic
    diagonal (K_00 self-influence) at every level; 1.0 is the exact diagonal
    (legacy), >1 empirically compensates the elasticity-dominated deep bins
    on fine grids. Preconditioner-side only: solutions are unchanged.

    ``haar=True`` switches every intermediate level (above the Cholesky base
    grid) to the Haar detail-split smoother: the intermediate operator's
    elastic term acts only on the 2x2-block detail with the level-dependent
    detail stiffness K_el(dx_l) ~ 0.504*dx_l, and the smoother step is scaled
    by the per-block D-orthogonal detail inverse W (see ``jacobi_smooth``),
    which produces exact zero-block-mean updates. Smooth (block-mean) error
    components are therefore never touched at level l -- 100% of the smooth
    residual passes down the V-cycle to the exact coarse solve, instead of
    being amplified by the K_00 diagonal as in the legacy cycle. The detail
    sweeps use OMEGAS_CHEB_M3 (product-polynomial damping over the detail
    band, bounded by lambda <= 2 unconditionally). ``k00_weight`` is ignored
    in this mode (the adaptive law compensates exactly the coupling that the
    projector now delegates to the coarse grid).

    ``k_el``, when given, is a per-level tuple of precomputed detail
    stiffnesses (hoisted out of the CG iteration path by ``solve_pressure``);
    otherwise it is derived from ``dx_l`` at trace time.
    """

    dx_l = dx_fine * (2**level)
    h_l = h_hierarchy[level]
    if k_el is not None:
        K_00_l = k_el[level]
    elif haar:
        K_00_l = boussinesq_detail_k(dx_l)
    else:
        K_00_l = k00_weight * boussinesq_cell_k0(dx_l)

    if level == max_levels - 1:
        N_c = r.shape[0]
        # Reconstruct the tuple using a static Python boolean
        e_flat = jax.scipy.linalg.cho_solve((A_cho_mat, False), r.flatten())
        return e_flat.reshape((N_c, N_c))

    omegas_l = OMEGAS_CHEB_M3 if haar else OMEGAS_SRJ_M3

    # Pre-smooth (starts at 0, so e_block is None and R(e) == 0 exactly)
    e = jacobi_smooth(
        jnp.zeros_like(r),
        r,
        h_l,
        dt,
        dx_l,
        stokes,
        K_00_l,
        omegas_l,
        haar=haar,
        e_block=None,
    )

    fluid_div = reynolds_divergence_from_h(e, h_l, dx_l)
    if haar:
        # R(e) == 0 holds exactly across the pre-smooth sweeps (zero-block-mean
        # updates), so R(K_el * e) == 0 and only the fluid divergence restricts
        res_coarse = restrict_residual(r + dt * stokes * fluid_div)
    else:
        # INEXACT but fast residual computation (diagonal elasticity only)
        res_coarse = restrict_residual(r - (K_00_l * e - dt * stokes * fluid_div))

    # Restrict, Recurse, Prolongate
    e_coarse = v_cycle(
        res_coarse,
        h_hierarchy,
        A_cho_mat,
        dt,
        dx_fine,
        stokes,
        level + 1,
        max_levels,
        k00_weight,
        haar,
        k_el,
    )
    e_fine = prolongate_correction(e_coarse)

    # Post-smooth (e_fine is the invariant 2x2 block mean of e + e_fine)
    e = jacobi_smooth(
        e + e_fine,
        r,
        h_l,
        dt,
        dx_l,
        stokes,
        K_00_l,
        omegas_l[::-1],
        haar=haar,
        e_block=e_fine,
    )

    return e


@jax.named_scope("solve_pressure")
@partial(
    jax.jit,
    static_argnames=[
        "maxiter",
        "grid_cfg",
        "use_cavitation",
        "count_iterations",
        "batch_solves",
        "haar_split",
        "haar_auto",
    ],
)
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
    dense_elastic_matrix: jnp.ndarray | None = None,
    pV_guess: jnp.ndarray | None = None,
    count_iterations: bool = False,
    batch_solves: bool = False,
    haar_split: bool = False,
    haar_auto: bool = False,
    haar_margin: float = 2.0,
    delta_s: jnp.ndarray | None = None,
    k00_weight: float = 1.0,
):

    if haar_auto and haar_split:
        raise ValueError(
            "haar_auto and haar_split are mutually exclusive: haar_auto "
            "dispatches between the two preconditioners per solve, "
            "haar_split forces the Haar branch statically."
        )

    if (
        cfg.scheme in (IntegrationScheme.LOAD_CONTROL, IntegrationScheme.INERTIAL)
        and use_cavitation
    ):
        raise ValueError(
            "Fatal: Cavitation (half-Sommerfeld) is mathematically incompatible "
            "with the algebraic pressure splitting used in LOAD_CONTROL "
            "and INERTIAL schemes."
        )

    max_levels = get_multigrid_levels(grid_cfg)
    N_coarsest = grid_cfg.N // (2 ** (max_levels - 1))

    # Step-invariant preconditioner data: reuse when provided (hoisted out of
    # the time loop by make_chunk_step); otherwise build here.
    if dense_elastic_matrix is None:
        k_fft_coarsest = precompute_elastic_kernels(
            N_coarsest, dx * (2 ** (max_levels - 1))
        )
        dense_elastic_matrix = build_dense_elastic_matrix(k_fft_coarsest, N_coarsest)

    # Per-step data: the conductivity hierarchy must reflect the updated guess.
    # The gap hierarchy (h per level) feeds the fused fluid operator in both
    # the matvec and the smoother; no face conductivities are materialized on
    # the per-iteration path (they would defeat GPU kernel fusion).
    h3_hierarchy = build_conductivity_hierarchy(h_eval, levels=max_levels)
    h_hierarchy = (h_eval,) + tuple(
        jnp.cbrt(jnp.maximum(h3_l, 0.0)) for h3_l in h3_hierarchy[1:]
    )
    h3_coarsest = h3_hierarchy[-1]
    dx_coarsest = dx * (2 ** (max_levels - 1))

    dense_fluid_matrix = build_dense_fluid_matrix(h3_coarsest, dx_coarsest, dt, stokes)
    A_dense = dense_elastic_matrix + dense_fluid_matrix

    # Pre-factorize the matrix and discard the dynamic boolean
    A_cho_mat, _ = jax.scipy.linalg.cho_factor(A_dense)

    # Haar detail stiffness per level, batched once per solve (level scalars
    # are step- and iteration-invariant); None keeps the legacy K_00 path.
    # haar_auto also needs the hierarchy prebuilt for its haar branch.
    k_el_hierarchy = (
        tuple(boussinesq_detail_k(dx * (2**lvl)) for lvl in range(max_levels))
        if (haar_split or haar_auto)
        else None
    )

    def A_op(p):
        # The diffusion operator relies on the updated conductivity guess
        return apply_linear_operator(p, h_eval, k_fft, dt, dx, stokes)

    def M_op(x):
        return v_cycle(
            x,
            h_hierarchy,
            A_cho_mat,  # Pass only the array
            dt,
            dx,
            stokes,
            level=0,
            max_levels=max_levels,
            k00_weight=k00_weight,
            haar=haar_split,
            k_el=k_el_hierarchy,
        )

    if haar_auto:
        # Per-solve regime dispatch: jax.lax.cond compiles both branches into
        # one program and executes only the taken one. The legacy branch runs
        # the pure K_00 diagonal (k00_weight=1.0, no adaptive law) and the
        # criterion's h* is consistent with that weight. NOTE: under
        # --batch_solves the vmap-of-cond rule evaluates BOTH branches
        # (select over batched outputs) -- results stay correct but the
        # runtime saving vanishes.
        def M_op_auto(x):
            return jax.lax.cond(
                haar_auto_pred(h_eval, dx, dt, stokes, haar_margin),
                lambda r: v_cycle(
                    r,
                    h_hierarchy,
                    A_cho_mat,
                    dt,
                    dx,
                    stokes,
                    level=0,
                    max_levels=max_levels,
                    k00_weight=1.0,
                    haar=True,
                    k_el=k_el_hierarchy,
                ),
                lambda r: v_cycle(
                    r,
                    h_hierarchy,
                    A_cho_mat,
                    dt,
                    dx,
                    stokes,
                    level=0,
                    max_levels=max_levels,
                    k00_weight=1.0,
                    haar=False,
                    k_el=None,
                ),
                x,
            )

        M_op = M_op_auto

    solver_kwargs = dict(x0=p_guess, tol=tol, maxiter=maxiter, M=M_op)

    if cfg.scheme in (IntegrationScheme.LOAD_CONTROL, IntegrationScheme.INERTIAL):
        # Warm starts: recover the previous base component from the stored
        # total (p = p0 + V * pV) so the p0 solve is not polluted by the
        # squeeze mode; the pV RHS (-dt * 1) is step-invariant, so the
        # previous pV is a near-optimal guess for the drifted operator
        if pV_guess is None:
            p0_x0 = p_guess
            pV_x0 = jnp.zeros_like(p_guess)
        else:
            p0_x0 = p_guess - v_guess * pV_guess
            pV_x0 = pV_guess

        # b0 and bV are explicit source terms; they evaluate the state at V = 0.
        # delta_s (exact rigid-topography increment within the step) enters b0
        # only: the shift schedule is prescribed kinematics, independent of
        # V^{n+1}, so the unit-squeeze lane bV is untouched.
        b0 = build_rhs(w_old, 0.0, dt, h_old=h_old, dx=dx, cfg=cfg, delta_s=delta_s)

        # bV isolates the unit squeeze mode (-dt * 1)
        bV = -dt * jnp.ones_like(h_old)

        if batch_solves:
            # Both lanes share the operator and preconditioner; vmap keeps
            # per-lane CG semantics (each lane's tolerance is relative to its
            # own RHS) and preserves stock cg's implicit-diff VJP. The batched
            # while_loop freezes converged lanes (carry and counter), so
            # per-lane iteration counts are preserved exactly under
            # count_iterations and the early-converged lane's solution only
            # jitters in place within tolerance.
            def solve_lane(b_i, x0_i):
                if count_iterations:
                    x_i, info = cg_diagnostic(
                        A_op, b_i, x0=x0_i, tol=tol, maxiter=maxiter, M=M_op
                    )
                    return x_i, info["iterations"], info["converged"]
                x_i, _ = cg(A_op, b_i, x0=x0_i, tol=tol, maxiter=maxiter, M=M_op)
                return x_i, jnp.asarray(-1.0), jnp.asarray(-1.0)

            sol = jax.vmap(solve_lane)(jnp.stack([b0, bV]), jnp.stack([p0_x0, pV_x0]))
            p0, pV = sol[0][0], sol[0][1]
            n_iters = (sol[1][0], sol[1][1])
            if count_iterations:
                converged = sol[2][0] & sol[2][1]
            else:
                converged = jnp.asarray(-1.0)
        elif count_iterations:
            # cg_diagnostic replicates stock cg's arithmetic exactly (plus an
            # iteration counter) but lacks the implicit-diff VJP, so it must
            # only be enabled for forward/benchmark runs
            p0, info0 = cg_diagnostic(
                A_op, b0, x0=p0_x0, tol=tol, maxiter=maxiter, M=M_op
            )
            pV, infoV = cg_diagnostic(
                A_op, bV, x0=pV_x0, tol=tol, maxiter=maxiter, M=M_op
            )
            n_iters = (info0["iterations"], infoV["iterations"])
            converged = info0["converged"] & infoV["converged"]
        else:
            p0, _ = cg(A_op, b0, x0=p0_x0, tol=tol, maxiter=maxiter, M=M_op)
            pV, _ = cg(A_op, bV, x0=pV_x0, tol=tol, maxiter=maxiter, M=M_op)
            n_iters = (jnp.asarray(-1.0), jnp.asarray(-1.0))
            converged = jnp.asarray(-1.0)

        load0 = jnp.sum(p0) * (dx * dx)
        loadV = jnp.sum(pV) * (dx * dx)

        if cfg.scheme == IntegrationScheme.LOAD_CONTROL:
            v_new = (target_load - load0) / loadV
        else:  # IntegrationScheme.INERTIAL (Implicit V^{n+1})
            # cfg.mass corresponds to the dimensionless mass M
            v_new = (cfg.mass * v_guess + dt * (load0 - target_load)) / (
                cfg.mass - dt * loadV
            )

        # Superposition of the exact future pressure field (no 3rd solve needed!)
        p_new = p0 + v_new * pV

        b = build_rhs(w_old, v_new, dt, h_old=h_old, dx=dx, cfg=cfg, delta_s=delta_s)
        residual_vec = b - A_op(p_new)
        final_residual = jnp.linalg.norm(residual_vec) / (jnp.linalg.norm(b) + 1e-15)
        p_sq_out = pV

    else:
        # Prescribed kinematics / fixed velocity regime
        b = build_rhs(w_old, v_guess, dt, h_old=h_old, dx=dx, cfg=cfg, delta_s=delta_s)

        if count_iterations:
            p_new, info = cg_diagnostic(
                A_op, b, x0=p_guess, tol=tol, maxiter=maxiter, M=M_op
            )
            n_iters = (info["iterations"], jnp.asarray(-1.0))
            converged = info["converged"]
        else:
            p_new, _ = cg(A_op, b, **solver_kwargs)
            n_iters = (jnp.asarray(-1.0), jnp.asarray(-1.0))
            converged = jnp.asarray(-1.0)
        v_new = v_guess

        residual_vec = b - A_op(p_new)
        final_residual = jnp.linalg.norm(residual_vec) / (jnp.linalg.norm(b) + 1e-15)
        p_sq_out = jnp.zeros_like(p_new)

    if use_cavitation:
        p_new = jnp.maximum(p_new, 0.0)

    return p_new, v_new, final_residual, p_sq_out, n_iters, converged
