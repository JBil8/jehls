import jax.numpy as jnp
from dataclasses import dataclass

@dataclass(frozen=True)
class GridConfig:
    N: int          # Number of grid points (N x N)
    L: float        # Domain length [-L/2, L/2]
    
    @property
    def dx(self) -> float:
        return self.L / self.N

@dataclass(frozen=True)
class PhysicsConfig:
    dt: float
    stokes: float   # Stokes number: St = m*V0 / (6*pi*eta*R^2)
    E_star: float   # Effective elastic modulus