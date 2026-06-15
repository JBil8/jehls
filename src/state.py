import jax.numpy as jnp
from flax import struct
from config import GridConfig

@struct.dataclass
class SimulationState:
    p: jnp.ndarray
    w: jnp.ndarray
    h: jnp.ndarray
    D: float
    V: float
    t: float
    step: int
    Fx: float = 0.0 # tangential force for tribology mode
    Fy: float = 0.0 
    residual: float = 0.0 # residual for convergence monitoring

def create_initial_state(grid: GridConfig, D_init: float, V_init: float,
                         t_init: float = 0.0) -> SimulationState:
    """
    Initializes the PyTree state. All arrays are explicitly sized and typed.
    """
    N = grid.N
    dx = grid.dx
    
    # Grid coordinates for initial geometry
    x = jnp.linspace(-grid.L/2, grid.L/2, N, endpoint=False) + dx/2
    X, Y = jnp.meshgrid(x, x, indexing='ij')
    R2 = X**2 + Y**2
    
    p0 = jnp.zeros((N, N), dtype=jnp.float64)
    w0 = jnp.zeros((N, N), dtype=jnp.float64)
    
    # TODO: Generalize to arbitrary initial shapes with grad and vmap
    h0 = D_init + R2 / 2.0 - w0
    
    return SimulationState(
        p=p0,
        w=w0,
        h=h0,
        D=D_init,
        V=V_init,
        t=t_init,
        step=0
    )