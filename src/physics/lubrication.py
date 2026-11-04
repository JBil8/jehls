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
def compute_face_conductivities_from_h(
    h: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Computes harmonic face conductivities (h3_E, h3_W, h3_N, h3_S)
    from the cell-centered gap h (no cbrt round-trip -- use on the hot path
    where h is native, e.g. the CG matvec).
    Linear extrapolation in h into ghost cells with a 0.5*h_interior floor
    preserves O(dx^2) face accuracy and strict positive-definiteness.
    Axis 0 = X (E/W), Axis 1 = Y (N/S).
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

    h3_pad = h_pad**3
    eps = 1e-15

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
    return h3_E, h3_W, h3_N, h3_S


@jit
def compute_face_conductivities(
    h3: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """h^3-input variant of compute_face_conductivities_from_h: re-derives
    h = cbrt(h3) for callers holding conductivity only (e.g. hierarchy levels).
    The cbrt makes this variant unfit for per-iteration hot paths.
    """
    return compute_face_conductivities_from_h(jnp.cbrt(jnp.maximum(h3, 0.0)))


@jit
def apply_fluid_operator_from_faces(
    p: jnp.ndarray,
    h3_E: jnp.ndarray,
    h3_W: jnp.ndarray,
    h3_N: jnp.ndarray,
    h3_S: jnp.ndarray,
    dx: float,
) -> jnp.ndarray:
    """div(h^3 grad(p)) from precomputed harmonic face conductivities.

    Same discretization as reynolds_divergence_from_h3 (p_ghost = -p_interior);
    takes the face conductivities as input so iterative callers can hoist them
    out of their sweeps when h3 is fixed.
    """
    p_pad = jnp.pad(p, 1, mode="constant", constant_values=0.0)
    p_pad = p_pad.at[0, 1:-1].set(-p[0, :])  # -X ghost (axis 0 start)
    p_pad = p_pad.at[-1, 1:-1].set(-p[-1, :])  # +X ghost (axis 0 end)
    p_pad = p_pad.at[1:-1, 0].set(-p[:, 0])  # -Y ghost (axis 1 start)
    p_pad = p_pad.at[1:-1, -1].set(-p[:, -1])  # +Y ghost (axis 1 end)

    dp_E = (p_pad[2:, 1:-1] - p_pad[1:-1, 1:-1]) / dx
    dp_W = (p_pad[1:-1, 1:-1] - p_pad[:-2, 1:-1]) / dx
    dp_N = (p_pad[1:-1, 2:] - p_pad[1:-1, 1:-1]) / dx
    dp_S = (p_pad[1:-1, 1:-1] - p_pad[1:-1, :-2]) / dx

    return (h3_E * dp_E - h3_W * dp_W + h3_N * dp_N - h3_S * dp_S) / dx


@jit
def reynolds_divergence_from_h3(
    p: jnp.ndarray, h3: jnp.ndarray, dx: float
) -> jnp.ndarray:
    """h^3-input variant (cbrt round-trip) for callers holding conductivity
    only; the fused from-h form is the GPU hot-path variant."""
    return reynolds_divergence_from_h(p, jnp.cbrt(jnp.maximum(h3, 0.0)), dx)


@jit
def reynolds_divergence(p: jnp.ndarray, h: jnp.ndarray, dx: float) -> jnp.ndarray:
    return reynolds_divergence_from_h(p, h, dx)


@jit
def reynolds_divergence_from_h(
    p: jnp.ndarray, h: jnp.ndarray, dx: float
) -> jnp.ndarray:
    """div(h^3 grad(p)) from the cell-centered gap h (no cbrt round-trip).

    GPU hot-path form: the extrapolated ghosts, harmonic face conductivities,
    gradients and boundary mirrors are one fused elementwise chain reading
    ``h`` and ``p`` -- do not split the face conductivities out on per-
    iteration paths, where materialized face arrays defeat kernel fusion.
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
    h3_pad = h_pad**3
    eps = 1e-15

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

    p_pad = jnp.pad(p, 1, mode="constant", constant_values=0.0)
    p_pad = p_pad.at[0, 1:-1].set(-p[0, :])  # -X ghost (axis 0 start)
    p_pad = p_pad.at[-1, 1:-1].set(-p[-1, :])  # +X ghost (axis 0 end)
    p_pad = p_pad.at[1:-1, 0].set(-p[:, 0])  # -Y ghost (axis 1 start)
    p_pad = p_pad.at[1:-1, -1].set(-p[:, -1])  # +Y ghost (axis 1 end)

    dp_E = (p_pad[2:, 1:-1] - p_pad[1:-1, 1:-1]) / dx
    dp_W = (p_pad[1:-1, 1:-1] - p_pad[:-2, 1:-1]) / dx
    dp_N = (p_pad[1:-1, 2:] - p_pad[1:-1, 1:-1]) / dx
    dp_S = (p_pad[1:-1, 1:-1] - p_pad[1:-1, :-2]) / dx

    return (h3_E * dp_E - h3_W * dp_W + h3_N * dp_N - h3_S * dp_S) / dx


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
