import numpy as np
from dataclasses import dataclass
from config import GridConfig, PhysicsConfig

@dataclass
class DimensionalSystem:
    R: float       # Radius [m]
    E_star: float  # Effective modulus [Pa]
    m: float       # Mass [kg]
    V0: float      # Impact velocity [m/s]
    eta: float     # Viscosity [Pa.s]

def compute_scales_parabola(sys: DimensionalSystem) -> dict:
    """
    Computes characteristic scales for a parabolic indenter (n=2).
    """
    # Kappa(2) / 2k = pi / (4R) for a parabola
    H = ((15.0 * sys.m * sys.V0**2) / (16.0 * sys.E_star * np.sqrt(sys.R)))**(2.0/5.0)
    L = np.sqrt(sys.R * H)
    P = (2.0 * sys.E_star / np.pi) * (H / L)
    tau = (sys.m * sys.V0) / (sys.E_star * L * H)
    
    return {"H": H, "L": L, "P": P, "tau": tau}

def physical_to_dimensionless(sys: DimensionalSystem) -> PhysicsConfig:
    scales = compute_scales_parabola(sys)
    
    # Stokes Number
    stokes = (scales["tau"] * scales["P"] * scales["H"]**2) / (12.0 * sys.eta * scales["L"]**2)
    
    return PhysicsConfig(
        dt=1e-3, # Dimensionless dt
        stokes=stokes,
        E_star=1.0 # E_star is absorbed into the scaling, effective dimensionless E* is 1.0
    )