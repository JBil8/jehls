from jax import numpy as jnp

"""Shared numeric constants for the EHL solver (values unchanged)."""

PTS_NEAR_CONTACT = 32
NUM_PROFILE_SNAPSHOTS = 10
HURST = 0.8
CHEVRON_TIP_EPS = 0.01
SPIRAL_CORE_RADIUS = 0.05
OMEGAS_SRJ_M2 = jnp.array([1.3895, 0.5617])
