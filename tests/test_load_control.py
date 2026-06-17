import jax.numpy as jnp
import pytest
from src.solvers.linear import solve_pressure
from config import PhysicsConfig, PhysicsMode
from numpy import testing as npt

def test_augmented_solver_consistency():
    # Setup Grid and Basic Geometry
    N = 256
    L = 2.0
    dx = L / N
    x = jnp.linspace(-L/2, L/2, N, endpoint=False) + dx/2
    X, Y = jnp.meshgrid(x, x, indexing='ij')
    
    # Rigid paraboloid
    R = 1.0
    h_old = 0.1 + (X**2 + Y**2) / (2.0 * R)
    w_old = jnp.zeros_like(h_old)
    K_fft = jnp.ones((2 * N, 2 * N)) # Dummy elastic kernel for test isolation
    
    # =======================================================
    # Phase 1: Kinematic Forward Solve
    # =======================================================
    # IMPACT mode automatically evaluates prescribe_load = False
    cfg_kinematic = PhysicsConfig(
        mode=PhysicsMode.IMPACT,
        dt=0.1, 
        stokes=100.0, 
        E_star=1.0, 
        beta_sliding=0.0
    )
    
    V_fixed = -1.0  # Approaching at constant velocity
    p_guess = jnp.zeros_like(h_old)
    
    p_kinematic, V_kinematic, _ = solve_pressure(
        p_guess, w_old, h_old, V_fixed, K_fft, cfg_kinematic.dt, dx, 
        cfg_kinematic.stokes, cfg_kinematic.E_star, cfg_kinematic
    )
    
    # Calculate the exact load this velocity generated
    target_load = float(jnp.sum(p_kinematic) * (dx * dx))
    
    # =======================================================
    # Phase 2: Load-Controlled Inverse Solve
    # =======================================================
    # TRIBOLOGY mode automatically evaluates prescribe_load = True
    cfg_load = PhysicsConfig(
        mode=PhysicsMode.TRIBOLOGY,
        dt=0.1, 
        stokes=100.0, 
        E_star=1.0, 
        beta_sliding=0.0, 
        target_load=target_load
    )
    
    # Intentionally bad guesses to force the solver to work
    bad_V_guess = 0.0
    bad_p_guess = jnp.zeros_like(h_old)
    
    p_load_ctrl, V_load_ctrl, _ = solve_pressure(
        bad_p_guess, w_old, h_old, bad_V_guess, K_fft, cfg_load.dt, dx, 
        cfg_load.stokes, cfg_load.E_star, cfg_load
    )
    
    # =======================================================
    # Assertions
    # =======================================================
    
    # The load-controlled solver must recover the exact fixed velocity
    npt.assert_allclose(V_load_ctrl, V_fixed, rtol=1e-5, atol=1e-5)
    
    # The pressure fields must be mathematically identical
    npt.assert_allclose(p_load_ctrl, p_kinematic, rtol=1e-5, atol=1e-5)