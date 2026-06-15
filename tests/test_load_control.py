import jax.numpy as jnp
import pytest
from src.solvers.linear import solve_pressure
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
    
    # Physics parameters
    dt = 0.1
    stokes = 100.0
    E_star = 1.0
    beta = 0.0
    
    # =======================================================
    # Phase 1: Kinematic Forward Solve
    # =======================================================
    V_fixed = -1.0  # Approaching at constant velocity
    p_guess = jnp.zeros_like(h_old)
    
    p_kinematic, V_kinematic, info_kin = solve_pressure(
        p_guess, w_old, h_old, V_fixed, beta, K_fft, dt, dx, 
        stokes, E_star, enable_sliding=False, prescribe_load=False,
    )
    
    # Calculate the exact load this velocity generated
    target_load = jnp.sum(p_kinematic) * (dx * dx)
    
    # =======================================================
    # Phase 2: Load-Controlled Inverse Solve
    # =======================================================
    # Intentionally bad guesses to force the solver to work
    bad_V_guess = 0.0
    bad_p_guess = jnp.zeros_like(h_old)
    
    p_load_ctrl, V_load_ctrl, info_load = solve_pressure(
        bad_p_guess, w_old, h_old, bad_V_guess, beta, K_fft, dt, dx, 
        stokes, E_star, enable_sliding=False, prescribe_load=True, 
        target_load=target_load
    )
    
    # =======================================================
    # Assertions
    # =======================================================
    
    # The load-controlled solver must recover the exact fixed velocity
    npt.assert_allclose(V_load_ctrl, V_fixed, rtol=1e-5, atol=1e-5)
    
    # The pressure fields must be mathematically identical
    npt.assert_allclose(p_load_ctrl, p_kinematic, rtol=1e-5, atol=1e-5)