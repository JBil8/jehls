from dataclasses import dataclass
from enum import Enum
import jax.numpy as jnp

@dataclass(frozen=True)
class PhysicsConfig:
    dt: float
    stokes: float
    E_star: float = 1.0 

    # sliding parameters
    enable_sliding: bool = True
    beta_sliding: float = 0.0  # dimensionless sliding parameter V_x / V_z
    prescribe_load: bool = False # for tribology mode
    target_load: float = 2.0 * jnp.pi / 3.0  # dimensionless normal load for tribology mode
    lambda_lub: float = 0.1 # Used instead of Stokes/Beta when prescribe_load=True

class ShapeType(Enum):
    AXISYMMETRIC = "axisymmetric"
    ELLIPSOID = "ellipsoid"
    LOBE = "lobe"

@dataclass
class ShapeConfig:
    type: ShapeType
    c: float  
    n: float  
    aspect_ratio: float = 1.0
    n_lobs: int = 3
    A_lobs: float = 0.1
    
    # roughneees
    add_roughness: bool = False
    roughness_amp: float = 0.01
    rough_freq : float = 5.0

class PatternType(Enum):
    NONE = "none"
    SINGLE_DIMPLE = "single_dimple"
    SINGLE_BUMP = "single_bump"
    WAVY_RIDGE = "wavy_ridge"

@dataclass(frozen=True)
class PatternConfig:
    enable: bool = False
    type: PatternType = PatternType.NONE
    amplitude: float = 0.05        # Depth or height of the pattern
    width: float = 0.1             # Spatial extent for single features
    wavelength: float = 0.2        # For periodic patterns
    start_x: float = -1.5          # Initial upstream position
    activation_time: float = 0.0   # Time when pattern begins fading in

@dataclass
class GridConfig:
    N: int
    L: float
    @property
    def dx(self) -> float:
        return self.L / self.N

@dataclass
class SimulationConfig:
    dt: float
    NT_ini: int
    NT_total: int
    chunk_size: int
    max_iter: int = 50
    tolerance: float = 1e-6

# --- Define the global parameters here ---
grid_cfg = GridConfig(N=526, L=3.0)
phys_cfg = PhysicsConfig(dt=1e-3, stokes=1000.0, E_star=1.0, prescribe_load=True, target_load=1.0, lambda_lub=0.1)
# shape_cfg = ShapeConfig(c=0.5, n=2.0, type=ShapeType.ELLIPSOID, aspect_ratio=1.5)
# shape_cfg = ShapeConfig(c=0.5, n=2.0, type=ShapeType.LOBE, n_lobs=3, A_lobs=0.15)
# shape_cfg = ShapeConfig(c=0.5, n=2.0, type=ShapeType.AXISYMMETRIC, add_roughness=True, roughness_amp=0.02, rough_freq=5.0)
shape_cfg = ShapeConfig(c=0.5, n=2.0, type=ShapeType.AXISYMMETRIC)
pattern_cfg = PatternConfig(enable=True, type=PatternType.SINGLE_BUMP, amplitude=0.05, wavelength=0.5, width=0.2, start_x=-grid_cfg.L/2, activation_time=0.0)

sim_cfg = SimulationConfig(dt=1e-3, NT_ini=500, NT_total=10000,
                           chunk_size=100, max_iter=500, tolerance=1e-6)