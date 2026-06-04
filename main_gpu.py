import os
# Ensure JAX targets the GPU and forces 64-bit precision
# os.environ["JAX_PLATFORM_NAME"] = "cuda"
# os.environ["JAX_ENABLE_X64"] = "True"

import time
import jax
import jax.numpy as jnp
from tqdm import tqdm

from config import GridConfig, PhysicsConfig
from src.state import SimulationState, create_initial_state
from src.physics.elasticity import precompute_elastic_kernels, compute_deformation
from src.solvers.linear import solve_pressure
from src.utils.io import StateRecorder

jax.config.update("jax_enable_x64", True)

# ----------------- CHUNKED LAX SCAN OPERATORS -----------------

def make_chunk_step(rigid_shape, K_fft, phys, grid, chunk_size):
    """Generates a closed physics step compatible with jax.lax.scan."""
    def chunk_inner_step(carry, _):
        state = carry
        
        # GMRES solver with explicitly restricted Krylov subspace restarts
        p_new, info = solve_pressure(
            p_guess=state.p, w_old=state.w, h_old=state.h, 
            V_new=state.V, K_fft=K_fft, dt=phys.dt, dx=grid.dx, 
            stokes=phys.stokes, E_star=phys.E_star,
            tol=1e-5, maxiter=50
        )
        
        w_new = compute_deformation(p_new, K_fft, phys.E_star)
        Force = jnp.sum(p_new) * grid.dx**2
        V_new = state.V + Force * phys.dt
        D_new = state.D + V_new * phys.dt
        h_new = D_new + rigid_shape - w_new
        
        state_next = state.replace(
            p=p_new, w=w_new, h=h_new, D=D_new, V=V_new, 
            t=state.t + phys.dt, step=state.step + 1
        )
        
        return state_next, (p_new, h_new, D_new, V_new, state.t + phys.dt)
    
    def scan_fn(state):
        # This executes the loop in XLA C++
        return jax.lax.scan(chunk_inner_step, state, None, length=chunk_size)
        
    return scan_fn
# ----------------- MAIN EXECUTION -----------------

def main():
    print(f"Running on Devices: {jax.devices()}")
    
    # Grid definition
    grid = GridConfig(N=128, L=2.0) # Expanded resolution for GPU execution
    phys = PhysicsConfig(dt=1e-4, stokes=1000.0, E_star=1.0)
    
    NT_ini = 100
    NT_total = 5000
    chunk_size = 50  # Number of steps executed entirely on GPU per iteration
    num_chunks = NT_total // chunk_size
    
    # Geometry & Kernels
    x = jnp.linspace(-grid.L/2, grid.L/2, grid.N, endpoint=False) + grid.dx/2
    X, Y = jnp.meshgrid(x, x, indexing='ij')
    rigid_shape = (X**2 + Y**2) / 2.0
    K_fft = precompute_elastic_kernels(grid.N, grid.dx)
    
    # Prescribed Initialization Curve
    t1 = -NT_ini * phys.dt
    Time_ini = jnp.linspace(t1, 0.0, NT_ini + 1, dtype=jnp.float64)
    D_ini = 1.0 - (Time_ini - (Time_ini**2) / (2.0 * t1))
    V_ini = -1.0 + Time_ini / t1
    
    state = create_initial_state(grid, D_init=D_ini[0], V_init=V_ini[0], t_init=t1)
    recorder = StateRecorder(record_interval=chunk_size, grid=grid)
    
    # 1. Prescribed initialization phase (compiled linear sequence)
    print("Executing initialization phase...")
    for i in range(NT_ini):
        # solve_pressure is wrapped inside step_prescribed
        p_new, _ = solve_pressure(state.p, state.w, state.h, V_ini[i+1], K_fft, phys.dt, grid.dx, phys.stokes, phys.E_star)
        w_new = compute_deformation(p_new, K_fft, phys.E_star)
        state = state.replace(p=p_new, w=w_new, h=D_ini[i+1] + rigid_shape - w_new, D=D_ini[i+1], V=V_ini[i+1], t=state.t + phys.dt, step=state.step + 1)

    # 2. Compile coupled dynamics chunk operator
    print("Compiling GPU chunk loop...")
    chunk_step_fn = jax.jit(make_chunk_step(rigid_shape, K_fft, phys, grid, chunk_size))
    
    # Execute a dummy pass to force compilation before timing begins
    _ = chunk_step_fn(state)
    
    t0 = time.perf_counter()
    print(f"Simulating {NT_total} coupled steps on GPU across {num_chunks} chunks...")
    
    for _ in tqdm(range(num_chunks)):
        # Run 50 steps entirely on GPU without returning to Python
        state, (p_history, h_history, D_history, V_history, t_history) = chunk_step_fn(state)
        
        # Safely extract only the final slice of the chunk to pass to the recorder
        last_state = SimulationState(
            p=p_history[-1], h=h_history[-1], w=state.w,
            D=float(D_history[-1]), V=float(V_history[-1]),
            t=float(t_history[-1]), step=int(state.step)
        )
        recorder.record(last_state)
        
        # Check early termination condition
        if float(state.V) > 0.95 and float(state.D) > 0.95:
            print(f"\nRebound detected early at t={state.t:.3f}")
            break

    print(f"Physics engine execution completed in {time.perf_counter() - t0:.3f} seconds.")
    
    os.makedirs("results", exist_ok=True)
    recorder.export_hdf5("results/gpu_simulation_output.h5", grid)

if __name__ == "__main__":
    main()
