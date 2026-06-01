import jax.numpy as jnp
from jax import jit

@jit
def reynolds_divergence(p: jnp.ndarray, h: jnp.ndarray, dx: float) -> jnp.ndarray:
    """
    Computes div(h^3 grad(p)) using a cell-centered conservative finite volume scheme.
    Enforces p = 0 at the domain boundaries.
    """
    # Pad p with 0.0 (Dirichlet boundary conditions)
    p_pad = jnp.pad(p, 1, mode='constant', constant_values=0.0)
    
    # Pad h by extending the edge values (zero-gradient boundary for thickness)
    h_pad = jnp.pad(h, 1, mode='edge')
    
    # Calculate h at the cell faces (arithmetic mean)
    h_E = (h_pad[1:-1, 2:] + h_pad[1:-1, 1:-1]) / 2.0
    h_W = (h_pad[1:-1, 1:-1] + h_pad[1:-1, :-2]) / 2.0
    h_N = (h_pad[2:, 1:-1] + h_pad[1:-1, 1:-1]) / 2.0
    h_S = (h_pad[1:-1, 1:-1] + h_pad[:-2, 1:-1]) / 2.0
    
    # Calculate pressure gradients at the cell faces
    dp_E = (p_pad[1:-1, 2:] - p_pad[1:-1, 1:-1]) / dx
    dp_W = (p_pad[1:-1, 1:-1] - p_pad[1:-1, :-2]) / dx
    dp_N = (p_pad[2:, 1:-1] - p_pad[1:-1, 1:-1]) / dx
    dp_S = (p_pad[1:-1, 1:-1] - p_pad[:-2, 1:-1]) / dx
    
    # Calculate fluxes across faces
    flux_E = (h_E**3) * dp_E
    flux_W = (h_W**3) * dp_W
    flux_N = (h_N**3) * dp_N
    flux_S = (h_S**3) * dp_S
    
    # Sum of fluxes to compute divergence in the cell
    div = (flux_E - flux_W) / dx + (flux_N - flux_S) / dx
    return div