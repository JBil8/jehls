import jax.numpy as jnp
from typing import NamedTuple

class SimState(NamedTuple):
    """
    The immutable state vector of the simulation at a specific time step.
    This structure is a valid JAX Pytree, meaning JAX can differentiate 
    through it automatically.
    
    All variables are dimensionless (following Liu et al., 2022).
    """
    # --- Field Variables (N x N) ---
    p: jnp.ndarray            # Pressure field (\bar{p})
    w_normal: jnp.ndarray     # Normal elastic deformation (\bar{w})
    
    # --- Scalar Variables (Wrapped in 0-d arrays) ---
    # We use arrays (jnp.array(1.0)) instead of floats so they survive JIT compilation.
    D: jnp.ndarray            # Rigid body position / Gap center (\bar{z})
    V: jnp.ndarray            # Velocity (\bar{v})
    t: jnp.ndarray            # Current time (\bar{t})

def create_initial_state(grid_cfg, p_init=None, w_init=None, D_init=0.0, V_init=0.0, t_init=0.0):
    """
    Helper function to initialize the state with correct shapes and types.
    """
    N = grid_cfg.N
    
    # Default fields to zero if not provided
    if p_init is None:
        p_init = jnp.zeros((N, N))
        
    if w_init is None:
        w_init = jnp.zeros((N, N))
        
    return SimState(
        p=p_init,
        w_normal=w_init,
        D=jnp.array(D_init, dtype=jnp.float64),
        V=jnp.array(V_init, dtype=jnp.float64),
        t=jnp.array(t_init, dtype=jnp.float64)
    )