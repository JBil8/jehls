import jax.numpy as jnp
from jax import jit


@jit
def compute_couette_term(h: jnp.ndarray, dx: float, beta: float) -> jnp.ndarray:
    """
    Computes (beta / 2) * dh/dx using finite differences along the X-axis.
    """
    dh_dx = jnp.zeros_like(h)

    # Interior: 2nd-order central difference
    dh_dx = dh_dx.at[1:-1, :].set((h[2:, :] - h[:-2, :]) / (2.0 * dx))

    # Boundaries: 1st-order forward/backward difference
    dh_dx = dh_dx.at[0, :].set((h[1, :] - h[0, :]) / dx)
    dh_dx = dh_dx.at[-1, :].set((h[-1, :] - h[-2, :]) / dx)

    return beta * dh_dx


@jit
def reynolds_divergence(p: jnp.ndarray, h: jnp.ndarray, dx: float) -> jnp.ndarray:
    """
    Computes div(h^3 grad(p)) using a cell-centered conservative finite volume scheme
    with harmonic averaging for face conductivities to properly model fluid resistance.
    """
    p_pad = jnp.pad(p, 1, mode="constant", constant_values=0.0)
    h_pad = jnp.pad(h, 1, mode="edge")

    # Compute conductivity
    h3_pad = h_pad**3
    eps = 1e-15

    # Calculate h^3 at the cell faces (harmonic mean: 2*A*B / (A+B+eps))
    h3_E = (
        2.0
        * h3_pad[1:-1, 2:]
        * h3_pad[1:-1, 1:-1]
        / (h3_pad[1:-1, 2:] + h3_pad[1:-1, 1:-1] + eps)
    )
    h3_W = (
        2.0
        * h3_pad[1:-1, 1:-1]
        * h3_pad[1:-1, :-2]
        / (h3_pad[1:-1, 1:-1] + h3_pad[1:-1, :-2] + eps)
    )
    h3_N = (
        2.0
        * h3_pad[2:, 1:-1]
        * h3_pad[1:-1, 1:-1]
        / (h3_pad[2:, 1:-1] + h3_pad[1:-1, 1:-1] + eps)
    )
    h3_S = (
        2.0
        * h3_pad[1:-1, 1:-1]
        * h3_pad[:-2, 1:-1]
        / (h3_pad[1:-1, 1:-1] + h3_pad[:-2, 1:-1] + eps)
    )

    # Calculate pressure gradients at the cell faces
    dp_E = (p_pad[1:-1, 2:] - p_pad[1:-1, 1:-1]) / dx
    dp_W = (p_pad[1:-1, 1:-1] - p_pad[1:-1, :-2]) / dx
    dp_N = (p_pad[2:, 1:-1] - p_pad[1:-1, 1:-1]) / dx
    dp_S = (p_pad[1:-1, 1:-1] - p_pad[:-2, 1:-1]) / dx

    # Calculate fluxes across faces
    flux_E = h3_E * dp_E
    flux_W = h3_W * dp_W
    flux_N = h3_N * dp_N
    flux_S = h3_S * dp_S

    # Sum of fluxes to compute divergence in the cell
    div = (flux_E - flux_W) / dx + (flux_N - flux_S) / dx
    return div


@jit
def compute_tangential_forces(
    p: jnp.ndarray,
    h: jnp.ndarray,
    dx: float,
    stokes: float,
    beta_x: float = 0.0,
    beta_y: float = 0.0,
):
    """
    Computes tangential forces (Fx, Fy) using form drag and viscous shear
    with strictly energy-conserving finite difference stencils.
    """
    # ---------------- X-AXIS GRADIENTS ----------------
    dh_dx = jnp.zeros_like(h)
    dh_dx = dh_dx.at[1:-1, :].set((h[2:, :] - h[:-2, :]) / (2.0 * dx))
    dh_dx = dh_dx.at[0, :].set((h[1, :] - h[0, :]) / dx)
    dh_dx = dh_dx.at[-1, :].set((h[-1, :] - h[-2, :]) / dx)

    dp_dx = jnp.zeros_like(p)
    dp_dx = dp_dx.at[1:-1, :].set((p[2:, :] - p[:-2, :]) / (2.0 * dx))
    dp_dx = dp_dx.at[0, :].set((p[1, :] - p[0, :]) / dx)
    dp_dx = dp_dx.at[-1, :].set((p[-1, :] - p[-2, :]) / dx)

    # ---------------- Y-AXIS GRADIENTS ----------------
    dh_dy = jnp.zeros_like(h)
    dh_dy = dh_dy.at[:, 1:-1].set((h[:, 2:] - h[:, :-2]) / (2.0 * dx))
    dh_dy = dh_dy.at[:, 0].set((h[:, 1] - h[:, 0]) / dx)
    dh_dy = dh_dy.at[:, -1].set((h[:, -1] - h[:, -2]) / dx)

    dp_dy = jnp.zeros_like(p)
    dp_dy = dp_dy.at[:, 1:-1].set((p[:, 2:] - p[:, :-2]) / (2.0 * dx))
    dp_dy = dp_dy.at[:, 0].set((p[:, 1] - p[:, 0]) / dx)
    dp_dy = dp_dy.at[:, -1].set((p[:, -1] - p[:, -2]) / dx)

    dA = dx * dx

    # Form Drag (Pressure projected onto topography gradients)
    fx_form = jnp.sum(p * dh_dx) * dA
    fy_form = jnp.sum(p * dh_dy) * dA

    # Viscous Shear (Couette + Poiseuille)
    tau_x = (beta_x / (6.0 * stokes * h)) + 0.5 * h * dp_dx
    tau_y = (beta_y / (6.0 * stokes * h)) + 0.5 * h * dp_dy

    fx_visc = jnp.sum(tau_x) * dA
    fy_visc = jnp.sum(tau_y) * dA

    return fx_form + fx_visc, fy_form + fy_visc


@jit
def restrict_conductivity(h3: jnp.ndarray) -> jnp.ndarray:
    """
    Downsamples the h^3 conductivity field by a factor of 2 using the harmonic mean.
    This preserves the physical flow resistance bottleneck across the coarse grid.
    """
    N, M = h3.shape

    # Add an epsilon to prevent division by zero in zero-gap regions
    h3_inv = 1.0 / (h3 + 1e-15)

    # Reshape into 2x2 blocks and apply the 2D harmonic mean formula
    blocks = h3_inv.reshape(N // 2, 2, M // 2, 2)
    h3_coarse = 4.0 / jnp.sum(blocks, axis=(1, 3))

    return h3_coarse


def build_conductivity_hierarchy(h: jnp.ndarray, levels: int = 4) -> tuple:
    """
    Precomputes the hierarchy of h^3 arrays for the multigrid V-cycle.
    This loops at trace-time to unroll into static XLA arrays.
    """
    h3 = h**3
    hierarchy = [h3]

    for _ in range(levels - 1):
        h3 = restrict_conductivity(h3)
        hierarchy.append(h3)

    return tuple(hierarchy)
