import jax.numpy as jnp


def get_impact_restitution_objective(initial_impact_velocity=-1.0, maximize=False):
    """Evaluates the restitution coefficient using the final rebound velocity."""

    def init_fn():
        return jnp.array(0.0)

    def update_fn(carry, history_chunk):
        # Overwrite with the last velocity of the current chunk
        return history_chunk[1][-1]

    def finalize_fn(final_v):
        restitution = jnp.maximum(0.0, final_v) / jnp.abs(initial_impact_velocity)
        return -restitution if maximize else restitution

    return init_fn, update_fn, finalize_fn


def get_tribology_friction_objective(maximize=False):
    """Evaluates accumulated tangential force during sliding."""

    def init_fn():
        return jnp.array(0.0)

    def update_fn(accumulated_friction, history_chunk):
        # history_chunk[5] is Fx (tangential force)
        return accumulated_friction + jnp.sum(jnp.abs(history_chunk[5]))

    def finalize_fn(accumulated_friction):
        # Gradients for the sum are identical in direction to the average;
        # dividing by total steps is mathematically redundant for the optimizer.
        return -accumulated_friction if maximize else accumulated_friction

    return init_fn, update_fn, finalize_fn
