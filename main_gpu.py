import os
import time
import jax
import jax.numpy as jnp
from tqdm import tqdm

from config import grid_cfg, phys_cfg, shape_cfg, sim_cfg, ShapeType, ShapeConfig 
from src.state import SimulationState, create_initial_state
from src.physics.elasticity import precompute_elastic_kernels, compute_deformation
from src.solvers.linear import solve_pressure
from src.physics.lubrication import compute_tangential_forces
from src.utils.io import StateRecorder

jax.config.update("jax_enable_x64", True)

# ----------------- CHUNKED LAX SCAN OPERATORS -----------------

def make_chunk_step(rigid_shape, K_fft, phys, grid, chunk_size):
    # Map dimensionless numbers based on the mode
    if phys.prescribe_load:
        effective_stokes = 1.0 / phys.lambda_lub
        effective_beta = 2.0
    else:
        effective_stokes = phys.stokes
        effective_beta = phys.beta_sliding

    def chunk_inner_step(carry, _):
        state = carry
        
        p_new, V_sol, final_residual = solve_pressure(
            p_guess=state.p, 
            w_old=state.w, 
            h_old=state.h, 
            V_guess=state.V, 
            beta=effective_beta, 
            K_fft=K_fft, 
            dt=phys.dt, 
            dx=grid.dx, 
            stokes=effective_stokes, 
            E_star=phys.E_star,
            enable_sliding=phys.enable_sliding,
            prescribe_load=phys.prescribe_load, 
            target_load=phys.target_load,
            tol=sim_cfg.tolerance, 
            maxiter=sim_cfg.max_iter
        )
        
        w_new = compute_deformation(p_new, K_fft, phys.E_star)
        
        if phys.prescribe_load:
            # Quasi-static mode
            V_new = V_sol
            fx_val, fy_val = compute_tangential_forces(
                p_new, state.h, grid.dx, 
                beta_x=effective_beta, beta_y=0.0 
            )
            history = (p_new, state.h, state.D, V_new, fx_val,
                      fy_val, final_residual, state.t + phys.dt)
            
        else:
            # Dynamic impact mode
            Force = jnp.sum(p_new) * grid.dx**2
            net_force = Force - phys.target_load 
            V_new = state.V + net_force * phys.dt
            history = (p_new, state.h, state.D, V_new,
                        final_residual, state.t + phys.dt)
            fx_val = jnp.array(0.0, dtype=jnp.float64)
            fy_val = jnp.array(0.0, dtype=jnp.float64)

        D_new = state.D + V_new * phys.dt
        h_new = D_new + rigid_shape + w_new
        
        state_next = state.replace(
            p=p_new, w=w_new, h=h_new, D=D_new, V=V_new, 
            t=state.t + phys.dt, step=state.step + 1,
            Fx=fx_val, Fy=fy_val
        )
        
        return state_next, history
    
    def scan_fn(state):
        """
        Executes a chunk of physics steps using jax.lax.scan. 
        The carry is the simulation state, and the output is a tuple of
        histories for pressure, film thickness, gap, velocity, and time.
        """
        return jax.lax.scan(chunk_inner_step, state, None, length=chunk_size)
        
    return scan_fn

def generate_base_shape(X, Y, cfg: ShapeConfig):
    if cfg.type == ShapeType.AXISYMMETRIC:
        R = jnp.sqrt(X**2 + Y**2)
        return cfg.c * (R ** cfg.n)
        
    elif cfg.type == ShapeType.ELLIPSOID:
        # Scales the Y-axis to create an elliptical footprint
        R_eff = jnp.sqrt(X**2 + (Y * cfg.aspect_ratio)**2)
        return cfg.c * (R_eff ** cfg.n)
    
    elif cfg.type == ShapeType.LOBE:
        R = jnp.sqrt(X**2 + Y**2)
        theta = jnp.arctan2(Y, X)
        lobe_pattern = 1.0 + cfg.A_lobs * jnp.cos(cfg.n_lobs * theta)
        return cfg.c * (R ** cfg.n) * lobe_pattern

    else:
        raise ValueError(f"Unknown shape type: {cfg.type}")

def apply_roughness(base_shape, X, Y, cfg: ShapeConfig):
    if not cfg.add_roughness:
        return base_shape
        
    # 2D sinusoidal cross-hatch pattern
    roughness = cfg.roughness_amp * jnp.sin(2.0 * jnp.pi * cfg.rough_freq * X) * \
                                jnp.sin(2.0 * jnp.pi * cfg.rough_freq * Y)
    return base_shape + roughness

# ----------------- MAIN EXECUTION -----------------

def main():
    print(f"Running on Device: {jax.devices()}")
    
    # Geometry & Kernels
    x = jnp.linspace(-grid_cfg.L/2, grid_cfg.L/2, grid_cfg.N, endpoint=False) + grid_cfg.dx/2
    X, Y = jnp.meshgrid(x, x, indexing='ij')
    
    base_shape = generate_base_shape(X, Y, shape_cfg)
    rigid_shape = apply_roughness(base_shape, X, Y, shape_cfg)
    K_fft = precompute_elastic_kernels(grid_cfg.N, grid_cfg.dx)
    
    # Altitude Buffer: Shift the starting height if roughness is active
    safety_buffer = 0.0
    if shape_cfg.add_roughness:
        safety_buffer = 1.5 * shape_cfg.roughness_amp
    
    t1 = -sim_cfg.NT_ini * sim_cfg.dt
    Time_ini = jnp.linspace(t1, 0.0, sim_cfg.NT_ini + 1, dtype=jnp.float64)
    
    if phys_cfg.prescribe_load:
        # ==========================================
        # TRIBOLOGY MODE INITIALIZATION
        # ==========================================
        # Map dimensionless numbers
        effective_stokes = 1.0 / phys_cfg.lambda_lub 
        effective_beta = 2.0 
        
        D_start = 0.1 + safety_buffer 
        D_ini = jnp.full_like(Time_ini, D_start)
        V_ini = jnp.zeros_like(Time_ini)
        
        # Divide the total initialization time into two phases
        NT_load = sim_cfg.NT_ini // 2
        NT_slide = sim_cfg.NT_ini - NT_load
        
        # Phase 1: Ramp Load (Squeeze only, no sliding)
        # We use endpoint=False so it perfectly connects to the steady phase
        load_ramp = jnp.linspace(0.0, phys_cfg.target_load, NT_load, endpoint=False)
        beta_zero = jnp.zeros(NT_load)
        
        # Phase 2: Steady Load, Ramp Velocity (Forming the EHL wedge)
        # Note: +1 is required to match the Time_ini array dimension (NT_ini + 1)
        load_steady = jnp.full(NT_slide + 1, phys_cfg.target_load)
        beta_ramp = jnp.linspace(0.0, effective_beta, NT_slide + 1)
        
        # Stitch arrays together for the integration loop
        Load_ini = jnp.concatenate([load_ramp, load_steady])
        Beta_ini = jnp.concatenate([beta_zero, beta_ramp])
        
    else:
        # ==========================================
        # IMPACT MODE INITIALIZATION
        # ==========================================
        effective_stokes = phys_cfg.stokes
        
        if phys_cfg.enable_sliding:
            Beta_ini = phys_cfg.beta_sliding * (1.0 - Time_ini / t1)
        else:
            Beta_ini = jnp.zeros_like(Time_ini)
            
        Load_ini = jnp.zeros_like(Time_ini)
        D_ini = (1.0 + safety_buffer) - (Time_ini - (Time_ini**2) / (2.0 * t1))
        V_ini = -1.0 + Time_ini / t1

    state = create_initial_state(grid_cfg, D_init=D_ini[0], V_init=V_ini[0], t_init=t1)
    recorder = StateRecorder(record_interval=sim_cfg.chunk_size, grid=grid_cfg)

    print("Executing initialization phase...")
    for i in range(sim_cfg.NT_ini):
        p_new, V_sol, _ = solve_pressure(
            state.p, state.w, state.h, state.V, Beta_ini[i+1], K_fft, 
            sim_cfg.dt, grid_cfg.dx, effective_stokes, phys_cfg.E_star, 
            phys_cfg.enable_sliding, phys_cfg.prescribe_load, Load_ini[i+1],
            tol=sim_cfg.tolerance, maxiter=sim_cfg.max_iter
        )
        
        w_new = compute_deformation(p_new, K_fft, phys_cfg.E_star)
        
        if phys_cfg.prescribe_load:
            current_V = V_sol
            current_D = state.D + current_V * sim_cfg.dt
        else:
            current_V = V_ini[i+1]
            current_D = D_ini[i+1]
            
        h_new = current_D + rigid_shape + w_new 
        
        state = state.replace(
            p=p_new, w=w_new, h=h_new, D=current_D, V=current_V, 
            t=state.t + sim_cfg.dt, step=state.step + 1
        )
    
    print("Compiling GPU chunk loop...")
    chunk_step_fn = jax.jit(make_chunk_step(rigid_shape, K_fft, phys_cfg, grid_cfg, sim_cfg.chunk_size))
    
    _ = chunk_step_fn(state)
    
    t0 = time.perf_counter()
    num_chunks = sim_cfg.NT_total // sim_cfg.chunk_size
    print(f"Simulating {sim_cfg.NT_total} coupled steps on GPU across {num_chunks} chunks...")
    
    for _ in tqdm(range(num_chunks)):
        state, history = chunk_step_fn(state)
        
        # Branch unpacking based on exact tuple structure returned by the factory
        if phys_cfg.prescribe_load:
            p_history, h_history, D_history, V_history, Fx_history, Fy_history, res_history, t_history = history
            fx_last = float(Fx_history[-1])
            fy_last = float(Fy_history[-1])
            res_last = float(res_history[-1])
        else:
            p_history, h_history, D_history, V_history, res_history, t_history = history
            fx_last = 0.0
            fy_last = 0.0
            res_last = float(res_history[-1])

        last_state = SimulationState(
            p=p_history[-1], h=h_history[-1], w=state.w,
            D=float(D_history[-1]), V=float(V_history[-1]),
            t=float(t_history[-1]), step=int(state.step),
            Fx=fx_last, Fy=fy_last, residual=res_last
        )
        recorder.record(last_state)
        
        # Rebound detection only makes sense for free impact scenarios
        if not phys_cfg.prescribe_load and float(state.D) > 1.0:
            print(f"\nRebound detected early at t={state.t:.3f}")
            break

    print(f"Physics engine execution completed in {time.perf_counter() - t0:.3f} seconds.")
    os.makedirs("results", exist_ok=True)
    recorder.export_hdf5("results/gpu_simulation_output.h5", grid_cfg)

if __name__ == "__main__":
    main()
