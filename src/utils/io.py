from dataclasses import asdict
from enum import Enum

import h5py
import numpy as np


class StateRecorder:
    def __init__(self, record_interval, grid):
        self.record_interval = record_interval
        self.history_p = []
        self.history_h = []
        self.history_t = []
        self.history_D = []
        self.history_V = []
        self.history_Force = []
        self.history_Fx = []
        self.history_Fy = []
        self.history_hc = []
        self.history_hmin = []
        self.history_residual = []
        self.grid = grid

    def record(self, state):
        self.history_p.append(np.array(state.p))
        self.history_h.append(np.array(state.h))
        self.history_t.append(state.t)
        self.history_D.append(state.D)
        self.history_V.append(state.V)

        p_np = np.array(state.p)
        h_np = np.array(state.h)

        self.history_Force.append(np.sum(p_np) * self.grid.dx**2)
        self.history_Fx.append(state.Fx)
        self.history_Fy.append(state.Fy)

        mid = self.grid.N // 2
        self.history_hc.append(h_np[mid, mid])
        self.history_hmin.append(np.min(h_np))
        self.history_residual.append(state.residual)

    def export_hdf5(
        self,
        filename: str,
        grid_cfg,
        phys_cfg,
        shape_cfg=None,
        pattern_cfg=None,
        sim_cfg=None,
    ):
        print(f"Exporting data to {filename}...")

        with h5py.File(filename, "w") as f:
            # Automatically serialize all dataclass attributes
            configs = {
                "grid": grid_cfg,
                "phys": phys_cfg,
                "shape": shape_cfg,
                "pattern": pattern_cfg,
                "sim": sim_cfg,
            }

            for prefix, cfg in configs.items():
                if cfg is None:
                    continue
                for k, v in asdict(cfg).items():
                    # HDF5 does not accept Enum objects directly, so extract the value
                    val = v.value if isinstance(v, Enum) else v
                    f.attrs[f"{prefix}_{k}"] = val

            # Alias for your visualization script
            f.attrs["mode"] = phys_cfg.scheme.value

            x = (
                np.linspace(-grid_cfg.L / 2, grid_cfg.L / 2, grid_cfg.N, endpoint=False)
                + grid_cfg.dx / 2
            )
            f.create_dataset("x_grid", data=x)
            f.create_dataset("time", data=np.array(self.history_t))
            f.create_dataset("D", data=np.array(self.history_D))
            f.create_dataset("V", data=np.array(self.history_V))
            f.create_dataset("Force", data=np.array(self.history_Force))
            f.create_dataset("Fx", data=np.array(self.history_Fx))
            f.create_dataset("Fy", data=np.array(self.history_Fy))
            f.create_dataset("h_central", data=np.array(self.history_hc))
            f.create_dataset("h_minimum", data=np.array(self.history_hmin))
            f.create_dataset("residual", data=np.array(self.history_residual))
            f.create_dataset("p_snapshots", data=np.stack(self.history_p, axis=0))
            f.create_dataset("h_snapshots", data=np.stack(self.history_h, axis=0))
