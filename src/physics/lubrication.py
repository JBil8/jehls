import jax.numpy as jnp
from jax import jit


@jit
def compute_couette_term(h: jnp.ndarray, dx: float, beta: float) -> jnp.ndarray:
    dh_dx = jnp.zeros_like(h)

    # Interior: 2nd-order central difference along axis 0 (X = sliding direction)
    dh_dx = dh_dx.at[1:-1, :].set((h[2:, :] - h[:-2, :]) / (2.0 * dx))

    # Boundaries: 2nd-order asymmetric (3-point) difference
    dh_dx = dh_dx.at[0, :].set((-3.0 * h[0, :] + 4.0 * h[1, :] - h[2, :]) / (2.0 * dx))
    dh_dx = dh_dx.at[-1, :].set(
        (3.0 * h[-1, :] - 4.0 * h[-2, :] + h[-3, :]) / (2.0 * dx)
    )

    return beta * dh_dx


@jit
def reynolds_divergence(p: jnp.ndarray, h: jnp.ndarray, dx: float) -> jnp.ndarray:
    # Ghost cells for strict 2nd-order Dirichlet (p=0) boundaries.
    # To place a p=0 condition strictly at the cell face (dx/2 away from the center),
    # the ghost cell must mirror the interior cell negatively: p_ghost = -p_center.
    # The boundary flux gradient is then exact:
    # (p_center - (-p_center)) / dx = 2*p_center / dx.
    p_pad = jnp.pad(p, 1, mode="constant", constant_values=0.0)
    p_pad = p_pad.at[0, 1:-1].set(-p[0, :])  # -X ghost (axis 0 start)
    p_pad = p_pad.at[-1, 1:-1].set(-p[-1, :])  # +X ghost (axis 0 end)
    p_pad = p_pad.at[1:-1, 0].set(-p[:, 0])  # -Y ghost (axis 1 start)
    p_pad = p_pad.at[1:-1, -1].set(-p[:, -1])  # +Y ghost (axis 1 end)

    # Linear extrapolation for h preserves the slope, avoiding 1st-order flattening
    h_pad = jnp.pad(h, 1, mode="constant")
    h_pad = h_pad.at[0, 1:-1].set(2.0 * h[0, :] - h[1, :])  # -X ghost
    h_pad = h_pad.at[-1, 1:-1].set(2.0 * h[-1, :] - h[-2, :])  # +X ghost
    h_pad = h_pad.at[1:-1, 0].set(2.0 * h[:, 0] - h[:, 1])  # -Y ghost
    h_pad = h_pad.at[1:-1, -1].set(2.0 * h[:, -1] - h[:, -2])  # +Y ghost

    # Positivity floor: extrapolation overshoots below zero for slopes steeper
    # than 2 per cell, which would flip the harmonic conductivity sign
    h_pad = jnp.maximum(h_pad, 0.0)

    h3_pad = h_pad**3
    eps = 1e-15

    # Face conductivities: E/W along axis 0 (X), N/S along axis 1 (Y) -- ij
    # convention (X varies along axis 0), harmonic averaging
    h3_E = (2.0 * h3_pad[2:, 1:-1] * h3_pad[1:-1, 1:-1]) / (
        h3_pad[2:, 1:-1] + h3_pad[1:-1, 1:-1] + eps
    )
    h3_W = (2.0 * h3_pad[:-2, 1:-1] * h3_pad[1:-1, 1:-1]) / (
        h3_pad[:-2, 1:-1] + h3_pad[1:-1, 1:-1] + eps
    )
    h3_N = (2.0 * h3_pad[1:-1, 2:] * h3_pad[1:-1, 1:-1]) / (
        h3_pad[1:-1, 2:] + h3_pad[1:-1, 1:-1] + eps
    )
    h3_S = (2.0 * h3_pad[1:-1, :-2] * h3_pad[1:-1, 1:-1]) / (
        h3_pad[1:-1, :-2] + h3_pad[1:-1, 1:-1] + eps
    )

    dp_E = (p_pad[2:, 1:-1] - p_pad[1:-1, 1:-1]) / dx
    dp_W = (p_pad[1:-1, 1:-1] - p_pad[:-2, 1:-1]) / dx
    dp_N = (p_pad[1:-1, 2:] - p_pad[1:-1, 1:-1]) / dx
    dp_S = (p_pad[1:-1, 1:-1] - p_pad[1:-1, :-2]) / dx

    div = (h3_E * dp_E - h3_W * dp_W) / dx + (h3_N * dp_N - h3_S * dp_S) / dx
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
    # X-AXIS GRADIENTS (Axis 0 = X, the sliding direction)
    dh_dx = jnp.zeros_like(h)
    dh_dx = dh_dx.at[1:-1, :].set((h[2:, :] - h[:-2, :]) / (2.0 * dx))
    dh_dx = dh_dx.at[0, :].set((-3.0 * h[0, :] + 4.0 * h[1, :] - h[2, :]) / (2.0 * dx))
    dh_dx = dh_dx.at[-1, :].set(
        (3.0 * h[-1, :] - 4.0 * h[-2, :] + h[-3, :]) / (2.0 * dx)
    )

    dp_dx = jnp.zeros_like(p)
    dp_dx = dp_dx.at[1:-1, :].set((p[2:, :] - p[:-2, :]) / (2.0 * dx))
    dp_dx = dp_dx.at[0, :].set((-3.0 * p[0, :] + 4.0 * p[1, :] - p[2, :]) / (2.0 * dx))
    dp_dx = dp_dx.at[-1, :].set(
        (3.0 * p[-1, :] - 4.0 * p[-2, :] + p[-3, :]) / (2.0 * dx)
    )

    # Y-AXIS GRADIENTS (Axis 1 = Y)
    dh_dy = jnp.zeros_like(h)
    dh_dy = dh_dy.at[:, 1:-1].set((h[:, 2:] - h[:, :-2]) / (2.0 * dx))
    dh_dy = dh_dy.at[:, 0].set((-3.0 * h[:, 0] + 4.0 * h[:, 1] - h[:, 2]) / (2.0 * dx))
    dh_dy = dh_dy.at[:, -1].set(
        (3.0 * h[:, -1] - 4.0 * h[:, -2] + h[:, -3]) / (2.0 * dx)
    )

    dp_dy = jnp.zeros_like(p)
    dp_dy = dp_dy.at[:, 1:-1].set((p[:, 2:] - p[:, :-2]) / (2.0 * dx))
    dp_dy = dp_dy.at[:, 0].set((-3.0 * p[:, 0] + 4.0 * p[:, 1] - p[:, 2]) / (2.0 * dx))
    dp_dy = dp_dy.at[:, -1].set(
        (3.0 * p[:, -1] - 4.0 * p[:, -2] + p[:, -3]) / (2.0 * dx)
    )

    dA = dx * dx

    fx_form = jnp.sum(p * dh_dx) * dA
    fy_form = jnp.sum(p * dh_dy) * dA

    tau_x = (beta_x / (6.0 * stokes * h)) + 0.5 * h * dp_dx
    tau_y = (beta_y / (6.0 * stokes * h)) + 0.5 * h * dp_dy

    fx_visc = jnp.sum(tau_x) * dA
    fy_visc = jnp.sum(tau_y) * dA

    return fx_form + fx_visc, fy_form + fy_visc


@jit
def restrict_conductivity(h3: jnp.ndarray) -> jnp.ndarray:
    N, M = h3.shape
    h3_inv = 1.0 / (h3 + 1e-15)
    blocks = h3_inv.reshape(N // 2, 2, M // 2, 2)
    h3_coarse = 4.0 / jnp.sum(blocks, axis=(1, 3))
    return h3_coarse


def build_conductivity_hierarchy(h: jnp.ndarray, levels: int = 4) -> tuple:
    h3 = h**3
    hierarchy = [h3]
    for _ in range(levels - 1):
        h3 = restrict_conductivity(h3)
        hierarchy.append(h3)
    return tuple(hierarchy)
