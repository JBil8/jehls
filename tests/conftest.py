import os

# Keep the suite off the GPU unless the caller explicitly selects a platform:
# on a GPU workstation JAX would otherwise preallocate most of the device and
# compete with interactive work. Must be set before ``import jax``.
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
