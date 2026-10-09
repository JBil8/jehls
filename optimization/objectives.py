import jax.lax as lax
import jax.numpy as jnp


def get_impact_restitution_objective(initial_impact_velocity=-1.0, maximize=False):
    """Evaluates the restitution coefficient using the final rebound velocity."""

    def init_fn():
        return jnp.array(0.0)

    def update_fn(carry, history_chunk):
        # Overwrite with the last velocity of the current chunk
        return history_chunk.V[-1]

    def finalize_fn(final_v):
        restitution = jnp.maximum(0.0, final_v) / jnp.abs(initial_impact_velocity)
        return -restitution if maximize else restitution

    return init_fn, update_fn, finalize_fn


def get_tribology_friction_objective(maximize=False, warmup_chunks=20):
    """Evaluates the mean tangential force after a warmup period."""

    def init_fn():
        # Metric state is now a tuple: (accumulated_friction, chunk_index)
        return jnp.array(0.0), jnp.array(0, dtype=jnp.int32)

    def update_fn(metric_state, history_chunk):
        acc_fric, chunk_idx = metric_state

        # Fx (tangential force). Average it over the current chunk.
        chunk_mean = jnp.mean(history_chunk.Fx)

        # Only add to the accumulator if we have passed the warmup phase
        new_acc = lax.cond(
            chunk_idx >= warmup_chunks,
            lambda _: acc_fric + chunk_mean,
            lambda _: acc_fric,
            operand=None,
        )

        return new_acc, chunk_idx + 1

    def finalize_fn(metric_state):
        acc_fric, total_chunks = metric_state

        # Calculate how many chunks were actually accumulated
        valid_chunks = jnp.maximum(1, total_chunks - warmup_chunks)

        # Compute the true time-averaged friction over the steady state
        final_friction = acc_fric / valid_chunks

        return -final_friction if maximize else final_friction

    return init_fn, update_fn, finalize_fn


OBJECTIVE_REGISTRY = {
    "impact_restitution": get_impact_restitution_objective,
    "tribology_friction": get_tribology_friction_objective,
}


def get_objective(name, **params):
    """Returns the ``(init_fn, update_fn, finalize_fn)`` triple for a
    registered objective name."""
    return OBJECTIVE_REGISTRY[name](**params)
