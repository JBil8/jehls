from jax import numpy as jnp

"""Shared numeric constants for the EHL solver (values unchanged)."""

PTS_NEAR_CONTACT = 32
NUM_PROFILE_SNAPSHOTS = 10
HURST = 0.8
CHEVRON_TIP_EPS = 0.01
SPIRAL_CORE_RADIUS = 0.05
OMEGAS_SRJ_M3 = jnp.array([1.6653, 0.8000, 0.5264])
# Chebyshev-M3 sweep cycle for the Haar detail smoother: the product
# prod_p (1 - omega_p * lam) is minimal over the detail band (bounded by
# lam(W L~) <= lam(D^-1 L~) <= 2 unconditionally).
OMEGAS_CHEB_M3 = jnp.array([1.1950, 0.8889, 0.5310])
