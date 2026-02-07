from typing import NamedTuple, Literal
import jax.numpy as jnp

class GridConfig(NamedTuple):
    N: int = 256
    L: float = 4.0
    dx: float = 4.0 / 256

class PhysicsConfig(NamedTuple):
    # Basic Params
    stokes: float = 20.0
    dt: float = 0.001
    
    # Force U_wall to be a tuple for hashing safety (or handle in main)
    # We can keep jnp.ndarray here but must pass tuple in main if using static_args
    U_wall: tuple = (0.0, 0.0) 
    
    # Control
    control_mode: int = 1   # 0: Displacement, 1: Force
    target_load: float = 1.0
    
    # Material
    E_star: float = 1.0 
    nu: float = 0.5
    
    # NEW: Derived params explicitly added here
    beta: float = 100.0
    z_initial: float = 0.5
    dc: float = 10e-6

class SolverConfig(NamedTuple):
    tol: float = 1e-6
    max_iter: int = 20
    linear_tol: float = 1e-4
    linear_max_iter: int = 100