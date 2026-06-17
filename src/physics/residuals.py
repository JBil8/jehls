import jax.numpy as jnp
import jax
from functools import partial
from src.physics.elasticity import compute_deformation
from src.physics.lubrication import reynolds_divergence, compute_couette_term
from config import PhysicsConfig, PhysicsMode

@jax.jit
def apply_linear_operator(p: jnp.ndarray, h_old: jnp.ndarray, K_fft: jnp.ndarray, 
                          dt: float, dx: float, stokes: float, E_star: float) -> jnp.ndarray:
    """
    Computes the action of the semi-implicit Jacobian on the pressure field p.
    L(p) = w(p) - dt * St * div(h_old³ grad(p))
    """
    # Compute elastic deformation for the trial pressure
    w_p = compute_deformation(p, K_fft, E_star) 
    
    # Compute conservative finite volume divergence
    div_p = reynolds_divergence(p, h_old, dx)
    
    # Assemble the linear operator
    return w_p - dt * stokes * div_p

@partial(jax.jit, static_argnames=['cfg'])
def build_rhs(w_old: jnp.ndarray, V_new: float, dt: float,
              h_old: jnp.ndarray, dx: float, 
              cfg: PhysicsConfig) -> jnp.ndarray:
    """
    Builds the known right-hand side vector for the semi-implicit GMRES solve.
    Dynamically injects Couette flow and Leidenfrost evaporation based on the config.
    """
    # Base normal squeeze kinematics (Impact / Adhesion)
    rhs = w_old - V_new * dt
    
    # Explicit Couette term (Tribology)
    if cfg.enable_sliding:
        couette = compute_couette_term(h_old, dx, cfg.beta_sliding)
        rhs -= dt * couette
        
    # Thermal evaporation source term (Leidenfrost)
    # Treated explicitly using h_old to avoid destroying the symmetry of the linear operator
    if cfg.mode == PhysicsMode.LEIDENFROST:
        rhs -= dt * cfg.thermal_factor / h_old
        
    return rhs