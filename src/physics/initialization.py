import jax.numpy as jnp
from config import PhysicsConfig, SimulationConfig, ShapeConfig, PhysicsMode

def get_initialization_arrays(sim_cfg: SimulationConfig, phys_cfg: PhysicsConfig, shape_cfg: ShapeConfig):
    """
    Generates the time-series arrays required for the initialization phase 
    based on the active PhysicsMode.
    """
    safety_buffer = 1.5 * shape_cfg.roughness_amp if shape_cfg.add_roughness else 0.0
    t1 = -sim_cfg.NT_ini * sim_cfg.dt
    Time_ini = jnp.linspace(t1, 0.0, sim_cfg.NT_ini + 1, dtype=jnp.float64)

    if phys_cfg.mode == PhysicsMode.IMPACT:
        effective_stokes = phys_cfg.stokes
        Beta_ini = phys_cfg.beta_sliding * (1.0 - Time_ini / t1) if phys_cfg.enable_sliding else jnp.zeros_like(Time_ini)
        Load_ini = jnp.zeros_like(Time_ini)
        D_ini = (1.0 + safety_buffer) - (Time_ini - (Time_ini**2) / (2.0 * t1))
        V_ini = -1.0 + Time_ini / t1
        
    elif phys_cfg.mode in (PhysicsMode.TRIBOLOGY, PhysicsMode.LEIDENFROST):
        effective_stokes = 1.0 / phys_cfg.lambda_lub 
        effective_beta = 2.0 
        
        D_start = 0.1 + safety_buffer 
        D_ini = jnp.full_like(Time_ini, D_start)
        V_ini = jnp.zeros_like(Time_ini)
        
        NT_load = sim_cfg.NT_ini // 2
        NT_slide = sim_cfg.NT_ini - NT_load
        
        load_ramp = jnp.linspace(0.0, phys_cfg.target_load, NT_load, endpoint=False)
        beta_zero = jnp.zeros(NT_load)
        load_steady = jnp.full(NT_slide + 1, phys_cfg.target_load)
        
        target_beta = effective_beta if phys_cfg.enable_sliding else 0.0
        beta_ramp = jnp.linspace(0.0, target_beta, NT_slide + 1)
        
        Load_ini = jnp.concatenate([load_ramp, load_steady])
        Beta_ini = jnp.concatenate([beta_zero, beta_ramp])

    elif phys_cfg.mode == PhysicsMode.ADHESION:
        effective_stokes = phys_cfg.stokes
        Beta_ini = jnp.zeros_like(Time_ini)
        Load_ini = jnp.zeros_like(Time_ini)
        
        # Start at a steady gap to allow fluid and elastic fields to equilibrate before pulling
        D_start = 0.1 + safety_buffer
        D_ini = jnp.full_like(Time_ini, D_start)
        V_ini = jnp.zeros_like(Time_ini)
        
    else:
        raise ValueError(f"Unknown PhysicsMode: {phys_cfg.mode}")

    return Time_ini, Beta_ini, Load_ini, D_ini, V_ini, effective_stokes