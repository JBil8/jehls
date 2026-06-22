from typing import List

import h5py
import jax
import numpy as np

from config import GridConfig, PhysicsConfig
from src.state import SimulationState


class StateRecorder:
    def __init__(self, record_interval: int, grid: GridConfig):
        self.record_interval = record_interval
        self.dx = grid.dx
        self.N = grid.N

        self.history_p: List[np.ndarray] = []
        self.history_h: List[np.ndarray] = []
        self.history_D: List[float] = []
        self.history_V: List[float] = []
        self.history_t: List[float] = []

        self.history_F: List[float] = []
        self.history_hc: List[float] = []
        self.minimum_h: List[float] = []

        self.history_Fx: List[float] = []
        self.history_Fy: List[float] = []
        self.history_residual: List[float] = []

    def record(self, state: SimulationState):
        if state.step % self.record_interval == 0:
            p_host = jax.device_get(state.p)
            h_host = jax.device_get(state.h)

            self.history_p.append(p_host)
            self.history_h.append(h_host)
            self.history_D.append(float(state.D))
            self.history_V.append(float(state.V))
            self.history_t.append(float(state.t))

            self.history_Fx.append(float(state.Fx))
            self.history_Fy.append(float(state.Fy))

            force = float(np.sum(p_host) * self.dx**2)
            self.history_F.append(force)

            self.minimum_h.append(float(np.min(h_host)))

            mid = self.N // 2
            self.history_hc.append(
                float(np.mean(h_host[mid - 1 : mid + 1, mid - 1 : mid + 1]))
            )
            self.history_residual.append(float(state.residual))

    def export_hdf5(self, filename: str, grid: GridConfig, phys_cfg: PhysicsConfig):
        """
        Writes the buffered data and embeds the physics configuration as metadata.
        """
        print(f"Exporting data to {filename}...")

        P_arr = np.stack(self.history_p, axis=0)
        H_arr = np.stack(self.history_h, axis=0)
        x = np.linspace(-grid.L / 2, grid.L / 2, grid.N, endpoint=False) + grid.dx / 2

        with h5py.File(filename, "w") as f:
            # Metadata
            f.attrs["scheme"] = phys_cfg.scheme.value
            f.attrs["beta_sliding"] = phys_cfg.beta_sliding
            f.attrs["thermal_factor"] = phys_cfg.thermal_factor

            # Grid & 1D Series
            f.create_dataset("x_grid", data=x)
            f.create_dataset("time", data=np.array(self.history_t))
            f.create_dataset("D", data=np.array(self.history_D))
            f.create_dataset("V", data=np.array(self.history_V))
            f.create_dataset("Force", data=np.array(self.history_F))
            f.create_dataset("h_central", data=np.array(self.history_hc))
            f.create_dataset("h_minimum", data=np.array(self.minimum_h))
            f.create_dataset("Fx", data=np.array(self.history_Fx))
            f.create_dataset("Fy", data=np.array(self.history_Fy))
            f.create_dataset("residual", data=np.array(self.history_residual))

            # 3D Spatiotemporal Data
            f.create_dataset(
                "p_snapshots", data=P_arr, compression="gzip", compression_opts=4
            )
            f.create_dataset(
                "h_snapshots", data=H_arr, compression="gzip", compression_opts=4
            )

        print("Export complete.")
