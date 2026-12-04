from collections.abc import Mapping

import jax.numpy as jnp
from jax.nn import sigmoid


def get_bounded_params(
    raw_vars: Mapping[str, jnp.ndarray],
    bounds: Mapping[str, tuple[float, float]],
) -> dict[str, jnp.ndarray]:
    """
    Maps raw unbounded variables to bounded physical variables.
    bounds is a dict of { "param_name": (min_val, max_val) }
    """
    bounded = {}
    for key, raw_val in raw_vars.items():
        min_val, max_val = bounds[key]
        bounded[key] = min_val + (max_val - min_val) * sigmoid(raw_val)
    return bounded
