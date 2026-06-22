import os

# Force 64-bit precision for finite volume stability
os.environ["JAX_ENABLE_X64"] = "True"

import os
import time

import jax
import jax.numpy as jnp
from tqdm import tqdm

from config import GridConfig, PhysicsConfig
from src.physics.elasticity import compute_deformation, precompute_elastic_kernels
from src.solvers.linear import solve_pressure
from src.state import SimulationState, create_initial_state
from src.utils.io import StateRecorder

jax.config.update("jax_enable_x64", True)

os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "True"

# ----------------- STEP FUNCTIONS -----------------


@jax.jit(static_argnames=("phys", "grid"))
def step_prescribed(
    state: SimulationState,
    D_next: float,
    V_next: float,
    rigid_shape: jnp.ndarray,
    K_fft: jnp.ndarray,
    phys: PhysicsConfig,
    grid: GridConfig,
) -> tuple[SimulationState, int]:
    """
    Initialization phase: D(t) and V(t) are prescribed to prevent initial pressure shocks.
    """
    p_new, info = solve_pressure(
        p_guess=state.p,
        w_old=state.w,
        h_old=state.h,
        V_new=V_next,
        K_fft=K_fft,
        dt=phys.dt,
        dx=grid.dx,
        stokes=phys.stokes,
        E_star=phys.E_star,
    )

    w_new = compute_deformation(p_new, K_fft, phys.E_star)
    h_new = D_next + rigid_shape - w_new

    state_new = state.replace(
        p=p_new,
        w=w_new,
        h=h_new,
        D=D_next,
        V=V_next,
        t=state.t + phys.dt,
        step=state.step + 1,
    )
    return state_new, info


@jax.jit(static_argnames=("phys", "grid"))
def step_dynamic(
    state: SimulationState,
    rigid_shape: jnp.ndarray,
    K_fft: jnp.ndarray,
    phys: PhysicsConfig,
    grid: GridConfig,
) -> tuple[SimulationState, int]:
    """
    Main dynamic phase: Velocity and Position updated via integrated fluid forces.
    """
    # 1. Solve pressure (semi-implicit: uses previous V as predictor)
    p_new, info = solve_pressure(
        p_guess=state.p,
        w_old=state.w,
        h_old=state.h,
        V_new=state.V,
        K_fft=K_fft,
        dt=phys.dt,
        dx=grid.dx,
        stokes=phys.stokes,
        E_star=phys.E_star,
    )

    # 2. Update elastic deformation
    w_new = compute_deformation(p_new, K_fft, phys.E_star)

    # 3. Compute macroscopic force and update kinematics
    Force = jnp.sum(p_new) * grid.dx**2
    V_new = state.V + Force * phys.dt
    D_new = state.D + V_new * phys.dt

    # 4. Update geometry
    h_new = D_new + rigid_shape - w_new

    state_new = state.replace(
        p=p_new,
        w=w_new,
        h=h_new,
        D=D_new,
        V=V_new,
        t=state.t + phys.dt,
        step=state.step + 1,
    )
    return state_new, info


# ----------------- MAIN ORCHESTRATION -----------------


def main():
    print(f"Devices available: {jax.devices()}")

    # 1. Configuration
    grid = GridConfig(N=128, L=6.0)
    phys = PhysicsConfig(dt=1e-3, stokes=1000.0, E_star=1.0)

    NT_ini = 100
    NT_max = 5000

    # 2. Grids and Precomputations
    x = jnp.linspace(-grid.L / 2, grid.L / 2, grid.N, endpoint=False) + grid.dx / 2
    X, Y = jnp.meshgrid(x, x, indexing="ij")
    rigid_shape = (X**2 + Y**2) / 2.0

    print("Precomputing FFT elastic kernels...")
    K_fft = precompute_elastic_kernels(grid.N, grid.dx)

    # 3. Initialization Trajectory (Smoothing the approach)
    t1 = -NT_ini * phys.dt
    Time_ini = jnp.linspace(t1, 0.0, NT_ini + 1, dtype=jnp.float64)
    time_pow = Time_ini**2
    D_ini = 1.0 - (Time_ini - time_pow / (2.0 * t1))
    V_ini = -1.0 + Time_ini / t1

    # Instantiate initial state (at start of initialization curve)
    state = create_initial_state(grid, D_init=D_ini[0], V_init=V_ini[0], t_init=t1)
    recorder = StateRecorder(record_interval=50, grid=grid)

    t0 = time.perf_counter()

    # --- PHASE 1: PRESCRIBED APPROACH ---
    print(f"Running Initialization Phase ({NT_ini} steps)...")
    for i in range(NT_ini):
        state, info = step_prescribed(
            state, D_ini[i + 1], V_ini[i + 1], rigid_shape, K_fft, phys, grid
        )

        if info > 0:
            print(f"Warning: GMRES hit max iterations at init step {i}")

    # --- PHASE 2: FULLY COUPLED DYNAMICS ---
    print("Running Dynamic Bouncing Phase...")
    for i in tqdm(range(NT_max)):
        state, info = step_dynamic(state, rigid_shape, K_fft, phys, grid)

        # Async buffer
        recorder.record(state)

        if info > 0:
            print(f"Warning: GMRES failed to converge at step {i}")

        # Rebound condition: Break if velocity approaches incoming speed and sphere is far away
        if float(state.V) > 0.95 and float(state.D) > 0.95:
            print(f"\nRebound detected at t={state.t:.3f}. Terminating early.")
            break

    print(f"Simulation complete in {time.perf_counter() - t0:.3f} seconds.")

    # 4. HDF5 Export
    recorder.export_hdf5("results/final_state.h5", grid)


if __name__ == "__main__":
    # Ensure results directory exists
    os.makedirs("results", exist_ok=True)
    main()
