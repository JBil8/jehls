import os

# Force JAX to use 64-bit precision at the environment level before it loads
os.environ["JAX_ENABLE_X64"] = "True"

import jax
import jax.numpy as jnp
import pytest

from config import GridConfig, ShapeConfig
from src.physics.initialization import setup_domain

# Ensure config is locked to 64-bit
jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("roughness_amp", [0.01, 0.1])
def test_roughness_amplitude(roughness_amp):
    """
    Verifies apply_fractal_roughness against the target RMS amplitude.

    Regression test for the dx axis bug: with indexing="ij" the meshgrid
    varies along axis 0, so dx must be read from X[1,0] - X[0,0]. The old
    X[0,1] - X[0,0] yielded dx=0, an all-zero PSD mask, and silently zero
    roughness.
    """
    grid_cfg = GridConfig(N=64, L=4.0)
    shape_cfg = ShapeConfig(add_roughness=True, roughness_amp=roughness_amp)

    _, _, _, base_shape, static_shape, _ = setup_domain(
        grid_cfg, shape_cfg, jax.random.PRNGKey(42)
    )

    roughness = static_shape - base_shape
    rms = float(jnp.sqrt(jnp.mean(roughness**2)))

    assert rms == pytest.approx(roughness_amp, rel=1e-9), (
        f"Roughness RMS {rms:.6f} != target {roughness_amp}"
    )
    assert float(jnp.max(jnp.abs(roughness))) > 0.0


def test_roughness_disabled_passthrough():
    """
    Verifies that add_roughness=False returns the base shape unchanged.
    """
    grid_cfg = GridConfig(N=64, L=4.0)
    shape_cfg = ShapeConfig(add_roughness=False)

    _, _, _, base_shape, static_shape, _ = setup_domain(
        grid_cfg, shape_cfg, jax.random.PRNGKey(42)
    )

    assert float(jnp.max(jnp.abs(static_shape - base_shape))) == 0.0
