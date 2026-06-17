from dataclasses import dataclass
from enum import Enum
import jax.numpy as jnp

class PhysicsMode(Enum):
    IMPACT = "impact"
    TRIBOLOGY = "tribology"
    LEIDENFROST = "leidenfrost"
    ADHESION = "adhesion"

class ShapeType(Enum):
    FLAT = "flat"
    AXISYMMETRIC = "axisymmetric"
    ELLIPSOID = "ellipsoid"
    LOBE = "lobe"

class PatternType(Enum):
    NONE = "none"
    SINGLE_DIMPLE = "single_dimple"
    SINGLE_BUMP = "single_bump"
    WAVY_RIDGE = "wavy_ridge"

@dataclass(frozen=True)
class GridConfig:
    N: int = 256
    L: float = 3.0
    
    @property
    def dx(self) -> float:
        return self.L / self.N

@dataclass(frozen=True)
class PhysicsConfig:
    mode: PhysicsMode = PhysicsMode.IMPACT
    
    dt: float = 1e-3
    E_star: float = 1.0 
    mass: float = 1.0

    # Fluid scaling parameters
    stokes: float = 1000.0
    lambda_lub: float = 0.1  # Overrides stokes in tribology mode

    # Kinematics & Loading
    beta_sliding: float = 0.0  # Sliding velocity
    target_load: float = 2.0 * jnp.pi / 3.0

    # Leidenfrost specific parameters (thermal_factor = 12 * eta * kappa * delta_T / (L_latent * rho))
    thermal_factor: float = 0.0  

    @property
    def enable_sliding(self) -> bool:
        return self.beta_sliding > 0.0

    @property
    def prescribe_load(self) -> bool:
        return self.mode in (PhysicsMode.TRIBOLOGY, PhysicsMode.LEIDENFROST)


@dataclass(frozen=True)
class ShapeConfig:
    type: ShapeType = ShapeType.AXISYMMETRIC
    c: float = 0.5
    n: float = 2.0
    aspect_ratio: float = 1.0
    n_lobs: int = 3
    A_lobs: float = 0.1
    
    # Body Roughness
    add_roughness: bool = False
    roughness_amp: float = 0.01
    rough_freq: float = 5.0

@dataclass(frozen=True)
class PatternConfig:
    # Wall Topography
    enable: bool = False
    type: PatternType = PatternType.NONE
    amplitude: float = 0.05
    width: float = 0.1
    wavelength: float = 0.2
    start_x: float = -1.5
    activation_time: float = 0.0

@dataclass(frozen=True)
class SimulationConfig:
    dt: float = 1e-3
    NT_ini: int = 500
    NT_total: int = 10000
    chunk_size: int = 100
    max_iter: int = 500
    tolerance: float = 1e-6