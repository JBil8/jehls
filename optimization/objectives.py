import jax.numpy as jnp


def get_impact_restitution_objective(initial_impact_velocity=-1.0):
    """Minimizes the restitution coefficient: max(V_rebound) / abs(V_impact)"""

    def init_fn():
        return -1.0  # Track maximum positive velocity

    def update_fn(max_v, history_chunk):
        # history_chunk[1] is V_history
        return jnp.maximum(max_v, jnp.max(history_chunk[1]))

    def finalize_fn(max_v):
        # Restitution coefficient = V_rebound / |V_impact|
        restitution = jnp.maximum(0.0, max_v) / jnp.abs(initial_impact_velocity)
        return restitution

    return init_fn, update_fn, finalize_fn


def get_tribology_friction_objective():
    """Minimizes accumulated tangential force during sliding."""

    def init_fn():
        return jnp.array(0.0)

    def update_fn(accumulated_friction, history_chunk):
        # Assuming history_chunk[5] corresponds to Fx (tangential force)
        return accumulated_friction + jnp.sum(jnp.abs(history_chunk[5]))

    def finalize_fn(accumulated_friction):
        return accumulated_friction

    return init_fn, update_fn, finalize_fn
