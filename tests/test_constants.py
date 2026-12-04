"""Import-time precision contract for the shared solver constants.

``src.constants`` builds ``jnp`` arrays at import time, so JAX's x64 flag must
already be live before the first solver import. ``src/__init__.py`` sets the
environment variable, which is exactly what a bare ``import src.constants`` in
a fresh process exercises.
"""

import os
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp

from src.constants import OMEGAS_CHEB_M3, OMEGAS_SRJ_M3

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_importing_src_enables_x64_before_jax_loads():
    """A fresh process gets float64 constants without any entry-point preamble."""
    env = dict(os.environ)
    env.pop("JAX_ENABLE_X64", None)
    env["JAX_PLATFORM_NAME"] = "cpu"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import src.constants as c; print(c.OMEGAS_SRJ_M3.dtype)",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "float64"


def test_smoother_weights_are_float64():
    assert OMEGAS_SRJ_M3.dtype == jnp.float64
    assert OMEGAS_CHEB_M3.dtype == jnp.float64
