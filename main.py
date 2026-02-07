import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import time

from config import GridConfig, PhysicsConfig, SolverConfig
from src.geometry import DimensionalSystem, get_dimensionless_groups, physical_to_dimensionless
from src.physics.elasticity import precompute_elastic_kernels
from src.state import create_initial_state
from src.solvers.newton import solve_timestep
from src.utils.viz import plot_paper_reproduction
from src.utils.io import save_checkpoint

jax.config.update("jax_enable_x64", True)

def main():
    print("=== JAX EHL Solver: Paper Reproduction (Liu et al. 2022) ===")
    
    # 1. Setup Parameters
    R = 1e-3
    dc = 10e-6
    E_star = 4e6
    z_bar_target = 0.5
    beta_target = 100.0
    
    phys_sys = DimensionalSystem(
        R=R, E_star=E_star, dc=dc, 
        z_initial = z_bar_target * dc 
    )
    
    # Grid Setup
    L_physical = 4.0 * float(jnp.sqrt(R*dc))
    N_points = 64
    dx_physical = L_physical / N_points  # <--- CALCULATE DX CORRECTLY
    
    grid_cfg = GridConfig(N=N_points, L=L_physical, dx=dx_physical) 
    
    L_bar, dx_bar = physical_to_dimensionless(grid_cfg, phys_sys)
    
    print(f"Targets -> beta: {beta_target}, z0: {z_bar_target}")
    
    # 2. Config Setup (Clean Version)
    # We pass the calculated values directly to the standard config
    run_cfg = PhysicsConfig(
        dt=0.001, 
        U_wall=(0.0, 0.0), 
        control_mode=0,       # Displacement Control
        beta=beta_target,
        z_initial=phys_sys.z_initial,
        dc=phys_sys.dc
    )
    
    run_grid_cfg = GridConfig(
        N=int(grid_cfg.N), 
        L=float(L_bar), 
        dx=float(dx_bar)
    )
    
    solver_cfg = SolverConfig(tol=1e-6, max_iter=20)
    
    # 3. Precompute Kernels
    print("Precomputing FFT Kernels...")
    kernels = precompute_elastic_kernels(run_grid_cfg)
    
    # 4. Initialization
    state = create_initial_state(
        run_grid_cfg, 
        D_init=z_bar_target,
        t_init=0.0
    )
    
    # 5. Time Loop
    t_end = 2.5 
    steps = int(t_end / run_cfg.dt)
    
    print(f"Starting Sim: {steps} steps, dt={run_cfg.dt}")
    
    history_D = []
    history_F = []
    times = []
    
    step_jit = jax.jit(solve_timestep, static_argnums=(3, 4, 5))
    
    start_time = time.time()
    for i in range(steps):
        # Direct Python call
        # with jax.disable_jit():
        #      state_next = solve_timestep(state, state, kernels, run_cfg, run_grid_cfg, solver_cfg)
        
        state_next = step_jit(state, state, kernels, run_cfg, run_grid_cfg, solver_cfg)

        if i % 10 == 0:  # Print more often to see progress
            # Force calculation of metrics to ensure we aren't just building a graph
            force = float(jnp.sum(state_next.p) * run_grid_cfg.dx**2)
            d_val = float(state_next.D)
            t_val = float(state_next.t)
            
            # Store history
            history_F.append(force)
            history_D.append(d_val)
            times.append(t_val)
            
            print(f"Step {i}/{steps} | t={t_val:.4f} | D={d_val:.4f} | Force={force:.4e}")
            
        state = state_next

    print(f"Done in {time.time() - start_time:.2f}s")
    
    save_checkpoint("results/final_state.npz", state, {"beta": beta_target})
    plot_paper_reproduction(state, history_D, history_F, times, run_grid_cfg)

if __name__ == "__main__":
    main()