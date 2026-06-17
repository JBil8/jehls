import jax
import jax.numpy as jnp
from src.physics.shapes import compute_dynamic_shape
from src.solvers.linear import solve_pressure
from src.physics.elasticity import compute_deformation
from src.physics.lubrication import compute_tangential_forces
from config import PhysicsConfig, GridConfig, SimulationConfig, PatternConfig, PhysicsMode

def make_chunk_step(X, Y, static_shape, pattern_cfg: PatternConfig, K_fft, 
                    phys_cfg: PhysicsConfig, grid: GridConfig, sim_cfg: SimulationConfig):
    """
    Factory function that builds the compiled JAX scan loop for a chunk of timesteps.
    """
    
    # Pre-determine effective fluid scaling for this mode
    if phys_cfg.prescribe_load:
        effective_stokes = 1.0 / phys_cfg.lambda_lub
        effective_beta = 2.0 if phys_cfg.enable_sliding else 0.0
    else:
        effective_stokes = phys_cfg.stokes
        effective_beta = phys_cfg.beta_sliding

    def chunk_inner_step(carry, _):
        state = carry
        
        # Dynamic Topography
        current_rigid_shape = compute_dynamic_shape(X, Y, state.t, static_shape, effective_beta, pattern_cfg)
        
        # Linear Solve
        p_new, V_sol, final_residual = solve_pressure(
            p_guess=state.p, w_old=state.w, h_old=state.h, V_guess=state.V, 
            K_fft=K_fft, dt=phys_cfg.dt, dx=grid.dx, 
            stokes=effective_stokes, E_star=phys_cfg.E_star, cfg=phys_cfg,
            tol=sim_cfg.tolerance, maxiter=sim_cfg.max_iter
        )
            
        # Elasticity
        w_new = compute_deformation(p_new, K_fft, phys_cfg.E_star)
        
        # Kinematics & Forces based on Mode
        if phys_cfg.prescribe_load: # TRIBOLOGY / LEIDENFROST
            V_new = V_sol
            Fx, Fy = compute_tangential_forces(p_new, state.h, grid.dx, beta_x=effective_beta, beta_y=0.0)
            fx_val, fy_val = Fx, Fy
        else:
            if phys_cfg.mode == PhysicsMode.IMPACT:
                Force = jnp.sum(p_new) * grid.dx**2
                net_force = Force - phys_cfg.target_load 
                V_new = state.V + (net_force / phys_cfg.mass) * phys_cfg.dt
            else: # ADHESION (Constant prescribed pull velocity)
                V_new = state.V 
                
            fx_val, fy_val = jnp.array(0.0, dtype=jnp.float64), jnp.array(0.0, dtype=jnp.float64)

        history = (p_new, state.h, state.D, V_new, fx_val, fy_val, final_residual, state.t + phys_cfg.dt)
            
        D_new = state.D + V_new * phys_cfg.dt
        h_new = D_new + current_rigid_shape + w_new
        
        state_next = state.replace(
            p=p_new, w=w_new, h=h_new, D=D_new, V=V_new, 
            t=state.t + phys_cfg.dt, step=state.step + 1,
            Fx=fx_val, Fy=fy_val, residual=final_residual
        )
        
        return state_next, history
    
    def scan_fn(state):
        return jax.lax.scan(chunk_inner_step, state, None, length=sim_cfg.chunk_size)
        
    return scan_fn