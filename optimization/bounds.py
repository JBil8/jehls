import jax.numpy as jnp
from jax.nn import sigmoid


def get_bounded_params(opt_vars):
    """
    Maps unbounded variables (-inf, inf) from the optimizer
    to strictly bounded physical variables using a sigmoid function.
    """
    return {
        # amplitude between 0.001 and 0.2 (scaled by characteristic gap)
        "amplitude": 0.001 + (0.2 - 0.001) * sigmoid(opt_vars["raw_amplitude"]),
        # wavelength between 0.1 and 1.5 to prevent Nyquist aliasing on the grid
        "wavelength": 0.1 + (1.5 - 0.1) * sigmoid(opt_vars["raw_wavelength"]),
        # phase_shift between 0 and 2*pi
        "phase_shift": 0.0 + (2 * jnp.pi - 0.0) * sigmoid(opt_vars["raw_phase_shift"]),
    }
