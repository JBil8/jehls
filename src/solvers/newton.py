import jax
import jax.numpy as jnp
import jax.scipy.sparse.linalg as spla
from jax.flatten_util import ravel_pytree
from functools import partial
from typing import Any

from ..physics.residuals import compute_global_residual
from ..state import SimState
# Absolute import from root config
from config import SolverConfig

def linearize_and_solve(
    x_flat: jnp.ndarray,
    rhs_flat: jnp.ndarray,
    residual_fn,
    unravel_fn,
    solve_cfg: SolverConfig
):
    """
    Solves the linear system J * dx = -R using GMRES (Matrix-Free).
    """
    
    # Define the Linear Operator A(v) = J * v
    def matvec_product(v_flat):
        # 1. Unravel vector v back to Pytree (w, p, D)
        v_tree = unravel_fn(v_flat)
        x_tree = unravel_fn(x_flat)
        
        # 2. Compute Jacobian-Vector Product: J(x) * v
        # primals_out, tangents_out = jax.jvp(fun, primals, tangents)
        _, jvp_val = jax.jvp(residual_fn, (x_tree,), (v_tree,))
        
        # 3. Ravel the result back to flat vector
        jvp_flat, _ = ravel_pytree(jvp_val)
        return jvp_flat

    # GMRES Solve
    # A * dx = rhs
    dx_flat, info = spla.gmres(
        matvec_product, 
        rhs_flat, 
        tol=solve_cfg.linear_tol, 
        maxiter=solve_cfg.linear_max_iter,
        restart=20
    )
    
    return dx_flat, info

@partial(jax.custom_jvp, nondiff_argnums=(2, 3, 4, 5))
def solve_timestep(
    state_prev: SimState,
    guess_curr: SimState,
    kernels: Any,
    phys_cfg: Any, 
    grid_cfg: Any,
    solve_cfg: SolverConfig = SolverConfig()
) -> SimState:
    """
    Solves for state_{t+1} using Newton-Raphson.
    """
    
    # 1. Define the Residual Function closed over fixed parameters
    def residual_wrapper(state_curr_tree):
        return compute_global_residual(state_curr_tree, state_prev, phys_cfg, grid_cfg, kernels)

    # 2. Flatten the initial guess
    active_vars = (guess_curr.w_normal, guess_curr.p, guess_curr.D)
    x_flat_init, unravel_fn = ravel_pytree(active_vars)
    
    # Helper to reconstruct full SimState from active vars
    def pack_state(active_vars_tuple):
        w, p, D = active_vars_tuple
        return SimState(p, w, D, guess_curr.V, guess_curr.t)

    # Helper wrapper that takes active vars only
    def active_residual_fn(active_tree):
        full_state = pack_state(active_tree)
        res_w, res_p, res_D = residual_wrapper(full_state)
        return (res_w, res_p, res_D)

    # 3. Newton Loop
    def body_fn(val):
        i, x_flat, _ = val
        
        # [DEBUG PRINT] Start of iteration
        # Note: This will only print if you disabled JIT in main.py
        # if i == 0:
        #      print("  Newton Start: Computing Initial Residual...")
        
        # a. Compute Residual R(x)
        x_tree = unravel_fn(x_flat)
        res_tree = active_residual_fn(x_tree)
        res_flat, _ = ravel_pytree(res_tree)
        
        # b. Solve J * dx = -R
        dx_flat, _ = linearize_and_solve(
            x_flat, -res_flat, active_residual_fn, unravel_fn, solve_cfg
        )
        
        # c. Update x = x + dx
        x_new_flat = x_flat + dx_flat
        
        # d. Check convergence
        err = jnp.linalg.norm(res_flat)
        
        # [DEBUG PRINT] Error metric
        # Cast to float to make it readable in console
        # print(f"  Newton Iter {i}: Residual Err = {float(err):.4e}")
        
        return (i + 1, x_new_flat, err)

    def cond_fn(val):
        i, _, err = val
        return jnp.logical_and(i < solve_cfg.max_iter, err > solve_cfg.tol)

    # Run Loop
    res_init_tree = active_residual_fn(active_vars)
    res_init_flat, _ = ravel_pytree(res_init_tree)
    init_err = jnp.linalg.norm(res_init_flat)
    
    init_val = (0, x_flat_init, init_err)
    
    final_iter, x_final_flat, final_err = jax.lax.while_loop(cond_fn, body_fn, init_val)
    
    # 4. Reconstruct Result
    w_final, p_final, D_final = unravel_fn(x_final_flat)
    
    # Post-process: Update Velocity V and Time t
    dt = phys_cfg.dt
    V_final = (D_final - state_prev.D) / dt
    t_final = state_prev.t + dt
    
    # Clamp negative pressures
    p_final = jnp.maximum(p_final, 0.0)
    
    return SimState(p_final, w_final, D_final, V_final, t_final)

@solve_timestep.defjvp
def solve_timestep_jvp(kernels, phys_cfg, grid_cfg, solve_cfg, primals, tangents):
    """
    Defines the implicit gradient (Adjoint Method) for the solver.
    """
    state_prev, guess_curr = primals
    d_state_prev, d_guess_curr = tangents
    
    # 1. Run the Forward Solver (Primal Pass)
    state_next = solve_timestep(state_prev, guess_curr, kernels, phys_cfg, grid_cfg, solve_cfg)
    
    # 2. Adjoint Solve
    active_next = (state_next.w_normal, state_next.p, state_next.D)
    x_flat, unravel_fn = ravel_pytree(active_next)
    
    def full_residual_fn(active_curr, s_prev, p_cfg):
        curr_full = SimState(active_curr[1], active_curr[0], active_curr[2], state_next.V, state_next.t)
        return compute_global_residual(curr_full, s_prev, p_cfg, grid_cfg, kernels)

    def forcing_fn(s_prev, dummy_guess): 
        return full_residual_fn(active_next, s_prev, phys_cfg)
        
    _, rhs_forcing_tree = jax.jvp(forcing_fn, (state_prev, guess_curr), (d_state_prev, d_guess_curr))
    rhs_forcing_flat, _ = ravel_pytree(rhs_forcing_tree)
    
    def residual_wrt_x(active_x):
        return full_residual_fn(active_x, state_prev, phys_cfg)
        
    d_x_next_flat, info = linearize_and_solve(
        x_flat, 
        -rhs_forcing_flat, 
        residual_wrt_x, 
        unravel_fn, 
        solve_cfg
    )
    
    d_w, d_p, d_D = unravel_fn(d_x_next_flat)
    
    # Reconstruct Tangent State
    dt = phys_cfg.dt
    d_D_prev = d_state_prev.D
    d_V = (d_D - d_D_prev) / dt
    d_t = 0.0 
    
    d_state_next = SimState(d_p, d_w, d_D, d_V, jnp.array(d_t))
    
    return state_next, d_state_next