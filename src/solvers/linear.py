"""Matrix-free pressure solver with geometric-multigrid preconditioning.

The semi-implicit Reynolds+Boussinesq system is solved by conjugate gradients
with a geometric multigrid V-cycle preconditioner. Each V-cycle level runs
either the legacy ``K_00``-diagonal weighted-Jacobi smoother or the Haar
detail-split smoother, dispatched per level by :func:`haar_level_pred`; the
coarsest level is an exact dense Cholesky solve of the elastic plus fluid
operator.

Load-control and inertial schemes split the pressure into a base (``p0``) and
a unit-squeeze (``pV``) lane and superpose them analytically, which avoids a
third solve per time step. The solver is preconditioner-side only: changing
the smoother or the dispatch threshold does not change the converged
solution.
"""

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
)
from src.physics.residuals import apply_linear_operator, build_rhs
from src.solvers.krylov_diagnostics import cg_diagnostic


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
    """Exact diagonal of the fluid operator from precomputed face terms.

    Computes the diagonal of ``-dt * stokes * div(h^3 grad(p))``. At boundary
    faces the Dirichlet ghost gives ``(p_i - p_ghost)/dx = 2*p_i/dx``, which
    doubles the face weight.

    Args:
        h3_E: East face conductivity.
        h3_W: West face conductivity.
        h3_N: North face conductivity.
        h3_S: South face conductivity.
        dt: Time step.
        dx: Grid spacing.
        stokes: Stokes number.

    Returns:
        The diagonal as an ``(N, N)`` array.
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
    """Exact fluid-operator diagonal from the cell-centred gap ``h``."""
    h3_E, h3_W, h3_N, h3_S = compute_face_conductivities_from_h(h)
    return compute_fluid_diagonal_from_faces(h3_E, h3_W, h3_N, h3_S, dt, dx, stokes)


@jax.jit
def compute_fluid_diagonal(
    h3: jnp.ndarray, dt: float, dx: float, stokes: float
) -> jnp.ndarray:
    """Exact fluid-operator diagonal from ``h^3``.

    Uses ``p_ghost = -p_interior``, so boundary faces see twice the interior
    weight. Callers already holding face conductivities should use
    :func:`compute_fluid_diagonal_from_faces` to avoid the ``cbrt`` round trip.

    Args:
        h3: Cell-centred gap cubed.
        dt: Time step.
        dx: Grid spacing.
        stokes: Stokes number.

    Returns:
        The diagonal as an ``(N, N)`` array.
    """
    h3_E, h3_W, h3_N, h3_S = compute_face_conductivities(h3)
    return compute_fluid_diagonal_from_faces(h3_E, h3_W, h3_N, h3_S, dt, dx, stokes)


@jax.jit
def restrict_residual(r: jnp.ndarray) -> jnp.ndarray:
    """4-to-1 arithmetic averaging restriction of a residual."""
    N, M = r.shape
    return r.reshape(N // 2, 2, M // 2, 2).mean(axis=(1, 3))


@jax.jit
def prolongate_correction(e_coarse: jnp.ndarray) -> jnp.ndarray:
    """Piecewise-constant prolongation of a coarse correction.

    This is the exact geometric adjoint of the 2x2 block-averaging
    restriction, which keeps the multigrid operator symmetric.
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
    """Stationary weighted Jacobi smoother on the diagonal preconditioner.

    The smoother uses the diagonal elasticity ``K_00`` and the exact fluid
    operator diagonal. The padded, extrapolated gap ``h_pad`` is
    loop-invariant and built once per call; each sweep computes the harmonic
    face conductivities, gradients and divergence as one fused elementwise
    chain reading ``h_pad`` and ``e``. This is memory-traffic-equivalent to
    the baseline smoother on GPU -- materializing precomputed face arrays
    here would defeat kernel fusion.

    With ``haar=True`` the Haar detail-split variant is used (D-orthogonal
    detail smoother, ``theta = 0``). The elastic term then acts only on the
    2x2-block detail: a block-mean pressure has non-zero net force and a
    long-range ``1/r`` deflection field, so its elastic response is not local
    and belongs on the coarser level. The step is scaled by the per-block
    D-orthogonal detail inverse

        W g = D^-1 ( g - P ( R(D^-1 g) / R(D^-1) ) ),

    where ``D^-1`` is hoisted per call. The following hold exactly for any
    gap profile:

    - ``R(W g) = 0``: updates never touch the 2x2 block means, so the coarse
      correction ``e_fine`` passed via ``e_block`` survives every sweep.
    - ``W P = 0``.
    - ``D W = I - P w^T`` is symmetric PSD and ``D^(1/2) W D^(1/2)`` is a
      per-block orthogonal projector (eigenvalues ``{0, 1, 1, 1}``), hence
      ``0 <= W <= D^-1`` and ``lambda(W L~) <= lambda(D^-1 L~) <= 2``
      unconditionally.

    ``K_00`` is then the Haar detail stiffness ``boussinesq_detail_k(dx)``
    (self-influence minus edge-neighbour influence), not the plain
    self-influence.

    Args:
        e: Current error iterate, shape ``(N, N)``.
        r: Residual to smooth, shape ``(N, N)``.
        h: Cell-centred gap on this level.
        dt: Time step.
        dx: Grid spacing on this level.
        stokes: Stokes number.
        K_00: Elastic diagonal weight (see above).
        omegas: Sweep weights, applied in order.
        haar: Enable the Haar detail-split variant.
        e_block: Loop-invariant 2x2 block mean of ``e``. ``None`` during
            pre-smoothing (``e`` starts at zero, so the block mean is
            identically zero); ``e_fine`` during post-smoothing, where the
            elastic term uses ``e_val - e_fine``.

    Returns:
        The smoothed error iterate, shape ``(N, N)``.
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
    """Number of multigrid levels for the V-cycle.

    Targets a coarsest grid of roughly ``N / 32`` cells, clamped to
    ``[32, 128]`` to bound the dense Cholesky cost. The floor also keeps the
    smallest supported grids at a single level.

    Args:
        grid_cfg: Grid configuration.

    Returns:
        The number of levels, including the fine grid.

    Raises:
        ValueError: If ``N`` is not divisible by the restriction stride.
    """
    # Attempt to keep the coarse grid at N / 32
    ideal_coarse_N = grid_cfg.N // 32

    # Floor at 32, ceiling at 128 (2.14 GB Cholesky factor)
    target_coarse_N = min(max(ideal_coarse_N, 32), 128)

    # max(1, ...): grids below the 32 floor (N < 32) would otherwise yield
    # level 0 -> 2**(levels-1) = 0.5 in solve_pressure and unbounded
    # recursion in v_cycle.
    levels = max(1, int(math.log2(grid_cfg.N)) - int(math.log2(target_coarse_N)) + 1)
    stride = 2 ** (levels - 1)
    if grid_cfg.N % stride:
        raise ValueError(
            f"N={grid_cfg.N} is not divisible by the multigrid restriction "
            f"stride {stride} ({levels} levels)"
        )
    return levels


def haar_level_pred(
    h_l: jnp.ndarray,
    dx_l: float,
    dt: float,
    stokes: float,
    margin: float = 2.0,
    r_contact: float = 0.32,
) -> jnp.ndarray:
    """Per-level elasticity-regime predicate for smoother dispatch.

    Returns ``True`` when the elasticity-dominated footprint
    (``h_l < margin * h*_l``) on level ``l`` covers more than a disk of radius
    ``r_contact``. Because ``h*_l`` scales with ``dx_l = 2^l * dx``, coarser
    levels trip the criterion earlier during approach while fine levels stay
    in the cheap SRJ mode during rebound peel-off. Evaluating this at level 0
    reproduces the former top-level dispatch exactly.

    Args:
        h_l: Gap on level ``l``.
        dx_l: Grid spacing on level ``l``.
        dt: Time step.
        stokes: Stokes number.
        margin: Depth multiplier on the cell-level stiffness scale ``h*_l``.
        r_contact: Minimum elasticity-dominated radius, in contact units
            (order one, so the threshold is independent of the domain size).

    Returns:
        A scalar boolean.

    Note:
        ``h* ~ dx``, so the measured patch area shrinks under grid refinement
        at fixed physics -- inherent to the cell-based stiffness balance.
    """
    h_star_l = jnp.cbrt(boussinesq_cell_k0(dx_l) * (dx_l**2) / (dt * stokes))
    elastic_area_l = jnp.sum(h_l < margin * h_star_l) * (dx_l**2)
    return elastic_area_l > jnp.pi * (r_contact**2)


# Columns per FFT batch when probing the identity in build_dense_elastic_matrix:
# bounds the setup transient (only one batch of (2n, 2n)-padded FFT
# intermediates is live at a time) at the cost of a few sequential passes.
DENSE_PROBE_BATCH = 1024


def build_coarsest_preconditioner(
    grid_cfg: GridConfig,
    multigrid_levels: int | None = None,
    dx: float | None = None,
) -> jnp.ndarray:
    """Build the step-invariant coarsest elastic matrix.

    This is the dense elastic operator used as the exact coarse solve of the
    V-cycle. It depends only on the grid (and on the number of levels), so the
    simulation, the initialization phase and the inverse-design loss all build
    it once instead of repeating the level arithmetic.

    Args:
        grid_cfg: Grid configuration.
        multigrid_levels: Total number of levels. Resolved from ``grid_cfg``
            when omitted.
        dx: Fine-grid spacing. Defaults to ``grid_cfg.dx``; the explicit
            argument exists for callers that solve on a rescaled grid.

    Returns:
        The dense elastic matrix, shape ``(n_coarsest**2, n_coarsest**2)``.
    """
    if multigrid_levels is None:
        multigrid_levels = get_multigrid_levels(grid_cfg)
    if dx is None:
        dx = grid_cfg.dx

    stride = 2 ** (multigrid_levels - 1)
    n_coarsest = grid_cfg.N // stride
    k_fft_coarsest = precompute_elastic_kernels(n_coarsest, dx * stride)
    return build_dense_elastic_matrix(k_fft_coarsest, n_coarsest)


def build_dense_elastic_matrix(
    k_fft_coarsest: jnp.ndarray, n_coarsest: int
) -> jnp.ndarray:
    """Exact dense elastic operator on the coarsest grid.

    The identity is probed in column batches of ``DENSE_PROBE_BATCH`` so only
    one batch of ``(2n, 2n)``-padded FFT intermediates is live at a time; a
    full vmap over all ``n^2`` columns would materialize about four of them
    concurrently (a ~35 GB transient at ``n_coarsest=128``). Small grids fit
    in one batch and keep the single-shot vmap. Per-column arithmetic is
    identical, so the built matrix matches the full-vmap result up to FFT
    round-off.

    Args:
        k_fft_coarsest: Elastic FFT kernel on the coarsest grid.
        n_coarsest: Side length of the coarsest grid.

    Returns:
        The dense elastic matrix, shape ``(n_coarsest**2, n_coarsest**2)``.
    """

    def apply_elastic_flat(p_flat):
        p_2d = p_flat.reshape((n_coarsest, n_coarsest))
        return compute_deformation(p_2d, k_fft_coarsest).flatten()

    n_sq = n_coarsest * n_coarsest
    eye = jnp.eye(n_sq)
    if n_sq <= DENSE_PROBE_BATCH:
        return jax.vmap(apply_elastic_flat)(eye).T
    return jax.lax.map(apply_elastic_flat, eye, batch_size=DENSE_PROBE_BATCH).T


def build_dense_fluid_matrix(
    h3: jnp.ndarray, dx: float, dt: float, stokes: float
) -> jnp.ndarray:
    """Dense fluid operator ``-dt * stokes * div(h^3 grad p)``.

    Matches :func:`src.physics.lubrication.reynolds_divergence` exactly,
    including the doubled boundary weights implied by ``p_ghost = -p``.

    Args:
        h3: Cell-centred gap cubed.
        dx: Grid spacing.
        dt: Time step.
        stokes: Stokes number.

    Returns:
        The dense operator, shape ``(n**2, n**2)``.
    """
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
    A_cho_mat: jnp.ndarray,
    dt: float,
    dx_fine: float,
    stokes: float,
    level: int = 0,
    max_levels: int = 4,
    haar_hierarchy: tuple | None = None,
    k_el_hierarchy: tuple | None = None,
    k00_hierarchy: tuple | None = None,
) -> jnp.ndarray:
    """Geometric-multigrid V-cycle with per-level smoother dispatch.

    Each intermediate level ``l`` (above the Cholesky base grid) carries its
    own dispatch flag ``haar_hierarchy[l]`` and stiffness pair
    ``K_haar_l = k_el_hierarchy[l]`` / ``K_legacy_l = k00_hierarchy[l]``:

    - legacy levels smooth with the SRJ-scheduled weighted Jacobi on the
      exact elastic diagonal ``K_00(dx_l) = boussinesq_cell_k0(dx_l)``;
    - Haar levels smooth with the D-orthogonal detail inverse ``W`` (see
      :func:`jacobi_smooth`) and the detail stiffness
      ``boussinesq_detail_k(dx_l) ~ 0.504 * dx_l``. The intermediate
      operator's elastic term acts only on the 2x2-block detail, so smooth
      (block-mean) error components are never touched at that level and the
      whole smooth residual passes down to the exact coarse solve. Detail
      sweeps use ``OMEGAS_CHEB_M3``, a product-polynomial damping over the
      detail band bounded by ``lambda <= 2`` unconditionally.

    Mixed hierarchies are structurally sound: the Haar post-smoother's
    ``e_block = e_fine`` invariant holds for any upstream coarse correction
    (prolongation is piecewise constant and ``R(e_pre) = 0`` from the Haar
    pre-smooth), and each level's pre/post pair is self-adjoint within its
    mode, so the composite ``M^-1`` stays symmetric PSD for any flag
    assignment. Since ``h*_l ~ dx_l``, coarse levels trip the Haar criterion
    earlier than fine levels -- the point of the per-level dispatch:
    intermediate grids are elasticity-dominated while the fine grid still
    profits from the cheap SRJ smoother.

    This is preconditioner-side only: the converged solution is unchanged.

    Args:
        r: Residual on the current level.
        h_hierarchy: Gap arrays by level (index ``l`` is level ``l``).
        A_cho_mat: Cholesky factor of the coarsest dense operator.
        dt: Time step.
        dx_fine: Fine-grid spacing; level spacings are ``dx_fine * 2**l``.
        stokes: Stokes number.
        level: Current level (recursion depth).
        max_levels: Total number of levels.
        haar_hierarchy: Per-level dispatch flags, one per intermediate level.
        k_el_hierarchy: Per-level Haar detail stiffness.
        k00_hierarchy: Per-level legacy ``K_00`` stiffness.

    Returns:
        The coarse-grid correction prolongated to the current level.

    Raises:
        ValueError: If the per-level dispatch arrays are missing on an
            intermediate level.
    """

    if level == max_levels - 1:
        N_c = r.shape[0]
        e_flat = jax.scipy.linalg.cho_solve((A_cho_mat, False), r.flatten())
        return e_flat.reshape((N_c, N_c))

    if haar_hierarchy is None or k_el_hierarchy is None or k00_hierarchy is None:
        raise ValueError(
            "v_cycle requires haar_hierarchy, k_el_hierarchy and k00_hierarchy "
            "on intermediate levels"
        )

    dx_l = dx_fine * (2**level)
    h_l = h_hierarchy[level]
    haar_l = haar_hierarchy[level]
    K_haar_l = k_el_hierarchy[level]
    K_legacy_l = k00_hierarchy[level]

    # 1. Pre-smooth + residual restriction (dispatched per level, O(1) graph size)
    def pre_haar(r_in):
        e_pre = jacobi_smooth(
            jnp.zeros_like(r_in),
            r_in,
            h_l,
            dt,
            dx_l,
            stokes,
            K_haar_l,
            OMEGAS_CHEB_M3,
            haar=True,
            e_block=None,
        )
        f_div = reynolds_divergence_from_h(e_pre, h_l, dx_l)
        res_c = restrict_residual(r_in + dt * stokes * f_div)
        return e_pre, res_c

    def pre_legacy(r_in):
        e_pre = jacobi_smooth(
            jnp.zeros_like(r_in),
            r_in,
            h_l,
            dt,
            dx_l,
            stokes,
            K_legacy_l,
            OMEGAS_SRJ_M3,
            haar=False,
            e_block=None,
        )
        f_div = reynolds_divergence_from_h(e_pre, h_l, dx_l)
        res_c = restrict_residual(r_in - (K_legacy_l * e_pre - dt * stokes * f_div))
        return e_pre, res_c

    e, res_coarse = jax.lax.cond(haar_l, pre_haar, pre_legacy, r)

    # 2. Single recursive call (keeps XLA HLO graph strictly linear in max_levels!)
    e_coarse = v_cycle(
        res_coarse,
        h_hierarchy,
        A_cho_mat,
        dt,
        dx_fine,
        stokes,
        level + 1,
        max_levels,
        haar_hierarchy,
        k_el_hierarchy,
        k00_hierarchy,
    )
    e_fine = prolongate_correction(e_coarse)

    # 3. Post-smooth (matching branch preserves exact V-cycle symmetry & SPD)
    def post_haar(args):
        e_in, e_f, r_in = args
        return jacobi_smooth(
            e_in + e_f,
            r_in,
            h_l,
            dt,
            dx_l,
            stokes,
            K_haar_l,
            OMEGAS_CHEB_M3[::-1],
            haar=True,
            e_block=e_f,
        )

    def post_legacy(args):
        e_in, e_f, r_in = args
        return jacobi_smooth(
            e_in + e_f,
            r_in,
            h_l,
            dt,
            dx_l,
            stokes,
            K_legacy_l,
            OMEGAS_SRJ_M3[::-1],
            haar=False,
            e_block=None,
        )

    return jax.lax.cond(haar_l, post_haar, post_legacy, (e, e_fine, r))


def _cg_solve(
    A_op,
    b: jnp.ndarray,
    x0: jnp.ndarray,
    tol: float,
    maxiter: int,
    M_op,
    count_iterations: bool,
):
    """Run one preconditioned CG solve and normalise its diagnostics.

    Args:
        A_op: Matrix-free operator callable.
        b: Right-hand side.
        x0: Initial guess.
        tol: Relative tolerance.
        maxiter: Iteration cap.
        M_op: Preconditioner callable.
        count_iterations: Use the diagnostic CG that also reports the
            iteration count and convergence flag. Forward-only.

    Returns:
        ``(x, n_iters, converged)``, with ``-1`` sentinels when
        ``count_iterations`` is off.
    """
    if count_iterations:
        # cg_diagnostic replicates stock cg's arithmetic exactly (plus an
        # iteration counter) but lacks the implicit-diff VJP, so it must only
        # be enabled for forward/benchmark runs
        x, info = cg_diagnostic(A_op, b, x0=x0, tol=tol, maxiter=maxiter, M=M_op)
        return x, info["iterations"], info["converged"]
    x, _ = cg(A_op, b, x0=x0, tol=tol, maxiter=maxiter, M=M_op)
    return x, jnp.asarray(-1.0), jnp.asarray(-1.0)


def _make_preconditioner(
    h_eval: jnp.ndarray,
    dt: float,
    dx: float,
    stokes: float,
    max_levels: int,
    dense_elastic_matrix: jnp.ndarray,
    haar_margin: float,
    r_contact: float,
):
    """Assemble the per-step V-cycle preconditioner closure.

    Builds the conductivity/gap hierarchy, the exact dense coarse operator
    (elastic plus fluid) and the per-level Haar dispatch, then closes them into
    the matrix-free ``M_op`` that CG applies. The gap changes every step, so
    this runs once per solve; only the elastic coarse part is hoisted out of
    the time loop by the caller.

    Args:
        h_eval: Gap whose conductivity is used for the explicit step.
        dt: Time step.
        dx: Fine-grid spacing.
        stokes: Stokes number.
        max_levels: Total number of multigrid levels.
        dense_elastic_matrix: Step-invariant coarsest elastic operator.
        haar_margin: Depth multiplier for the per-level Haar dispatch.
        r_contact: Radius threshold for the per-level Haar dispatch.

    Returns:
        The preconditioner callable ``M_op(x)``.
    """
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

    k_el_hierarchy = tuple(
        boussinesq_detail_k(dx * (2**lvl)) for lvl in range(max_levels - 1)
    )
    k00_hierarchy = tuple(
        boussinesq_cell_k0(dx * (2**lvl)) for lvl in range(max_levels - 1)
    )
    haar_hierarchy = tuple(
        haar_level_pred(
            h_hierarchy[lvl], dx * (2**lvl), dt, stokes, haar_margin, r_contact
        )
        for lvl in range(max_levels - 1)
    )

    def M_op(x):
        return v_cycle(
            x,
            h_hierarchy,
            A_cho_mat,
            dt,
            dx,
            stokes,
            level=0,
            max_levels=max_levels,
            haar_hierarchy=haar_hierarchy,
            k_el_hierarchy=k_el_hierarchy,
            k00_hierarchy=k00_hierarchy,
        )

    return M_op


def _relative_residual(b: jnp.ndarray, A_op, p_new: jnp.ndarray) -> jnp.ndarray:
    """Relative residual ``||b - A p|| / (||b|| + 1e-15)`` of a solved step."""
    residual_vec = b - A_op(p_new)
    return jnp.linalg.norm(residual_vec) / (jnp.linalg.norm(b) + 1e-15)


def _solve_split_lanes(
    A_op,
    M_op,
    cfg: PhysicsConfig,
    w_old: jnp.ndarray,
    h_old: jnp.ndarray,
    p_guess: jnp.ndarray,
    v_guess: float,
    pV_guess: jnp.ndarray | None,
    dt: float,
    dx: float,
    target_load: float,
    tol: float,
    maxiter: int,
    count_iterations: bool,
    batch_solves: bool,
    delta_s: jnp.ndarray | None,
):
    """Two-lane ``p0``/``pV`` solve for ``LOAD_CONTROL`` and ``INERTIAL``.

    The lanes share one operator and one preconditioner; the scheme then picks
    ``V`` and superposes ``p = p0 + V * pV``, so no third solve is needed.

    Args:
        A_op: Matrix-free operator callable.
        M_op: Preconditioner callable.
        cfg: Physics configuration carrying the split scheme and mass.
        w_old: Previous-step elastic deformation.
        h_old: Previous-step gap used by the fluid operator.
        p_guess: Previous-step total pressure (CG warm start).
        v_guess: Previous-step velocity.
        pV_guess: Previous-step squeeze-mode pressure (CG warm start).
        dt: Time step.
        dx: Fine-grid spacing.
        target_load: Target load for the selected scheme.
        tol: Relative CG tolerance.
        maxiter: Maximum CG iterations per lane.
        count_iterations: Record CG iteration counts (forward-only).
        batch_solves: Vmap the two lanes onto one batched CG loop.
        delta_s: Rigid-topography increment; enters the ``p0`` lane only.

    Returns:
        ``(p_new, v_new, final_residual, p_sq_out, n_iters, converged)``.
    """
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
            return _cg_solve(A_op, b_i, x0_i, tol, maxiter, M_op, count_iterations)

        sol = jax.vmap(solve_lane)(jnp.stack([b0, bV]), jnp.stack([p0_x0, pV_x0]))
        p0, pV = sol[0][0], sol[0][1]
        n_iters = (sol[1][0], sol[1][1])
        if count_iterations:
            converged = sol[2][0] & sol[2][1]
        else:
            converged = jnp.asarray(-1.0)
    else:
        p0, n0, c0 = _cg_solve(A_op, b0, p0_x0, tol, maxiter, M_op, count_iterations)
        pV, nV, cV = _cg_solve(A_op, bV, pV_x0, tol, maxiter, M_op, count_iterations)
        n_iters = (n0, nV)
        if count_iterations:
            converged = c0 & cV
        else:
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
    final_residual = _relative_residual(b, A_op, p_new)
    return p_new, v_new, final_residual, pV, n_iters, converged


def _solve_prescribed(
    A_op,
    M_op,
    cfg: PhysicsConfig,
    w_old: jnp.ndarray,
    h_old: jnp.ndarray,
    p_guess: jnp.ndarray,
    v_guess: float,
    dt: float,
    dx: float,
    tol: float,
    maxiter: int,
    count_iterations: bool,
    delta_s: jnp.ndarray | None,
):
    """Single solve at the prescribed velocity (one CG lane).

    Args:
        A_op: Matrix-free operator callable.
        M_op: Preconditioner callable.
        cfg: Physics configuration (source terms and Couette speed).
        w_old: Previous-step elastic deformation.
        h_old: Previous-step gap used by the fluid operator.
        p_guess: Previous-step pressure (CG warm start).
        v_guess: Prescribed velocity.
        dt: Time step.
        dx: Fine-grid spacing.
        tol: Relative CG tolerance.
        maxiter: Maximum CG iterations.
        count_iterations: Record the CG iteration count (forward-only).
        delta_s: Rigid-topography increment within the step.

    Returns:
        ``(p_new, v_guess, final_residual, p_sq_out, n_iters, converged)``.
        ``p_sq_out`` is zero: there is no squeeze-mode lane.
    """
    b = build_rhs(w_old, v_guess, dt, h_old=h_old, dx=dx, cfg=cfg, delta_s=delta_s)

    p_new, n_iters_p, converged_p = _cg_solve(
        A_op, b, p_guess, tol, maxiter, M_op, count_iterations
    )
    n_iters = (n_iters_p, jnp.asarray(-1.0))
    if count_iterations:
        converged = converged_p
    else:
        converged = jnp.asarray(-1.0)

    final_residual = _relative_residual(b, A_op, p_new)
    return p_new, v_guess, final_residual, jnp.zeros_like(p_new), n_iters, converged


@jax.named_scope("solve_pressure")
@partial(
    jax.jit,
    static_argnames=[
        "maxiter",
        "grid_cfg",
        "use_cavitation",
        "count_iterations",
        "batch_solves",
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
    haar_margin: float = 2.0,
    r_contact: float = 0.32,
    delta_s: jnp.ndarray | None = None,
):
    """Solve the coupled pressure system for one time step.

    Assembles the semi-implicit operator ``A = elastic + fluid`` evaluated at
    the current gap, solves it with preconditioned conjugate gradients, and
    returns the pressure together with the velocity implied by the selected
    integration scheme.

    For ``LOAD_CONTROL`` and ``INERTIAL`` the solve runs in two lanes sharing
    one operator and one preconditioner: ``p0`` (base, evaluated at
    ``V = 0``) and ``pV`` (unit squeeze, RHS ``-dt``). The scheme then picks
    ``V`` either to match ``target_load`` or from the implicit rigid-body
    update, and the final pressure is the exact superposition
    ``p = p0 + V * pV`` -- no third solve is required. Both lanes warm-start
    from the previous step (``p_sq`` stores ``pV``; ``p0`` is recovered as
    ``p - V * pV``). ``PRESCRIBED_KINEMATICS`` solves the single system at
    the given ``v_guess``.

    Args:
        p_guess: Previous-step total pressure (CG warm start).
        w_old: Previous-step elastic deformation.
        h_old: Previous-step gap used by the fluid operator.
        h_eval: Gap whose conductivity is used for the explicit step.
        v_guess: Previous-step velocity.
        k_fft: Elastic FFT kernel on the fine grid.
        dt: Time step.
        dx: Fine-grid spacing.
        stokes: Stokes number.
        target_load: Target load for the load-control and inertial schemes.
        cfg: Physics configuration; also carries the integration scheme.
        grid_cfg: Grid configuration. Static, so changing it recompiles.
        tol: Relative CG tolerance.
        maxiter: Maximum CG iterations per lane.
        use_cavitation: Apply the half-Sommerfeld clamp. Incompatible with
            the pressure splitting of ``LOAD_CONTROL`` and ``INERTIAL``.
        dense_elastic_matrix: Step-invariant coarsest elastic operator. Built
            here when omitted; production callers hoist it out of the loop.
        pV_guess: Previous-step squeeze-mode pressure (CG warm start).
        count_iterations: Use the diagnostic CG that records iteration
            counts. Forward-only: it has no implicit-diff VJP.
        batch_solves: Vmap the two lanes onto one batched CG loop. Identical
            arithmetic, but both branches of the per-level dispatch are
            evaluated, so it is off by default.
        haar_margin: Depth multiplier for the per-level Haar dispatch.
        r_contact: Radius threshold for the per-level Haar dispatch.
        delta_s: Exact rigid-topography increment within the step. Enters the
            ``p0`` lane only; ``None`` for shift-independent geometries.

    Returns:
        A tuple ``(p_new, v_new, final_residual, p_sq_out, n_iters,
        converged)``. ``n_iters`` is ``(n_iter_p0, n_iter_pV)`` and
        ``converged`` is a 0/1 flag; both are ``-1`` when
        ``count_iterations`` is off.

    Raises:
        ValueError: If cavitation is requested with a split-pressure scheme.
    """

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

    # Step-invariant preconditioner data: reuse when provided (hoisted out of
    # the time loop by make_chunk_step); otherwise build here.
    if dense_elastic_matrix is None:
        dense_elastic_matrix = build_coarsest_preconditioner(grid_cfg, max_levels, dx)

    def A_op(p):
        # The diffusion operator relies on the updated conductivity guess
        return apply_linear_operator(p, h_eval, k_fft, dt, dx, stokes)

    M_op = _make_preconditioner(
        h_eval,
        dt,
        dx,
        stokes,
        max_levels,
        dense_elastic_matrix,
        haar_margin,
        r_contact,
    )

    if cfg.scheme in (IntegrationScheme.LOAD_CONTROL, IntegrationScheme.INERTIAL):
        p_new, v_new, final_residual, p_sq_out, n_iters, converged = _solve_split_lanes(
            A_op,
            M_op,
            cfg,
            w_old,
            h_old,
            p_guess,
            v_guess,
            pV_guess,
            dt,
            dx,
            target_load,
            tol,
            maxiter,
            count_iterations,
            batch_solves,
            delta_s,
        )
    else:
        p_new, v_new, final_residual, p_sq_out, n_iters, converged = _solve_prescribed(
            A_op,
            M_op,
            cfg,
            w_old,
            h_old,
            p_guess,
            v_guess,
            dt,
            dx,
            tol,
            maxiter,
            count_iterations,
            delta_s,
        )

    if use_cavitation:
        p_new = jnp.maximum(p_new, 0.0)

    return p_new, v_new, final_residual, p_sq_out, n_iters, converged
