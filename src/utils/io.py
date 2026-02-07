import numpy as np
import os
import jax.numpy as jnp
from ..state import SimState

def save_checkpoint(path: str, state: SimState, meta_data: dict = None):
    """
    Saves the SimState to a .npz file.
    """
    # Convert JAX arrays to Numpy for saving
    data = {
        'p': np.array(state.p),
        'w_normal': np.array(state.w_normal),
        'D': np.array(state.D),
        'V': np.array(state.V),
        't': np.array(state.t)
    }
    
    if meta_data:
        data.update(meta_data)
        
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **data)
    print(f"Checkpoint saved: {path}")

def load_checkpoint(path: str) -> SimState:
    """
    Loads a SimState from a .npz file.
    """
    data = np.load(path)
    
    # Convert back to JAX arrays (if needed immediately, though JAX accepts NP)
    return SimState(
        p=jnp.array(data['p']),
        w_normal=jnp.array(data['w_normal']),
        D=jnp.array(data['D']),
        V=jnp.array(data['V']),
        t=jnp.array(data['t'])
    )