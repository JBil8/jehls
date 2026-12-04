"""JEHLS: JAX-based 2D elastohydrodynamic lubrication solver.

The solver is float64-only. Setting the environment flag here means it is live
before any ``src`` submodule imports JAX, so importing e.g.
``src.solvers.linear`` directly yields the same dtype configuration as the
``main.py`` entry point. ``setdefault`` respects an explicit user setting; the
entry points still call ``jax.config.update`` as documented in
``docs/design/gotchas.rst``.
"""

import os

os.environ.setdefault("JAX_ENABLE_X64", "True")
