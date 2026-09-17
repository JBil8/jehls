import jax.numpy as jnp

from config import GridConfig


def grid_coords(grid_cfg: GridConfig):
    """Cell-centered coordinates on the EHL domain: returns (x, X, Y)."""
    x = (
        jnp.linspace(-grid_cfg.L / 2, grid_cfg.L / 2, grid_cfg.N, endpoint=False)
        + grid_cfg.dx / 2
    )
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    return x, X, Y
