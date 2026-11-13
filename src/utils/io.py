import os
from dataclasses import asdict
from enum import Enum

import h5py
import numpy as np

from src.state import ChunkHistory
from src.utils.grid import grid_coords

# Chunks buffered in host memory before a scalar write+flush. Amortizes the
# per-chunk h5 file-open/resize/flush cost. A crash loses at
# most this many chunks of scalars; grid snapshots are written immediately.
SCALAR_FLUSH_EVERY = 20

# 1D Scalar Arrays (one resizable dataset per key)
SCALAR_KEYS = [
    "time",
    "D",
    "V",
    "Force",
    "Fx",
    "Fy",
    "h_central",
    "h_minimum",
    "residual",
    "x_shift",
    "n_iter_p0",
    "n_iter_pV",
    "converged",
]


def redirect_output(run_dir: str) -> None:
    """Redirects stdout and stderr to run.out / run.err inside the run directory."""
    out_fd = os.open(
        os.path.join(run_dir, "run.out"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    )
    err_fd = os.open(
        os.path.join(run_dir, "run.err"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    )
    os.dup2(out_fd, 1)
    os.dup2(err_fd, 2)


class StateRecorder:
    def __init__(
        self,
        filename: str,
        grid_cfg,
        phys_cfg,
        shape_cfg=None,
        pattern_cfg=None,
        sim_cfg=None,
    ):
        self.filename = filename
        self.grid_cfg = grid_cfg
        self._scalar_buffer = {key: [] for key in SCALAR_KEYS}

        print(f"Initializing HDF5 stream at {self.filename}...")

        # Create the file and initialize all datasets with infinite maxshape
        with h5py.File(self.filename, "w") as f:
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
                    val = v.value if isinstance(v, Enum) else v
                    if val is None:
                        # h5py cannot store None (object dtype); a None config
                        # value means "unspecified -> adaptive default"
                        continue
                    f.attrs[f"{prefix}_{k}"] = val

            f.attrs["mode"] = phys_cfg.scheme.value

            x, _, _ = grid_coords(grid_cfg)
            f.create_dataset("x_grid", data=np.asarray(x))

            # 1D Scalar Arrays
            for key in SCALAR_KEYS:
                f.create_dataset(key, shape=(0,), maxshape=(None,), dtype=float)

            # 3D Grid Arrays (Time, X, Y). One snapshot = one chunk: appending a
            # snapshot is a single-chunk write instead of h5py's auto-chunked
            # partial-chunk rewrites (measured ~350x faster at N=1024).
            N = grid_cfg.N
            f.create_dataset(
                "p_snapshots",
                shape=(0, N, N),
                maxshape=(None, N, N),
                chunks=(1, N, N),
                dtype=float,
                compression="gzip",
            )
            f.create_dataset(
                "h_snapshots",
                shape=(0, N, N),
                maxshape=(None, N, N),
                chunks=(1, N, N),
                dtype=float,
                compression="gzip",
            )

    def record_scalars(self, history: ChunkHistory):
        """Buffers one chunk of per-step diagnostics in host memory; the
        buffer is written to HDF5 every SCALAR_FLUSH_EVERY chunks."""
        data_map = {
            "time": np.asarray(history.t),
            "D": np.asarray(history.D),
            "V": np.asarray(history.V),
            "Force": np.asarray(history.Force),
            "Fx": np.asarray(history.Fx),
            "Fy": np.asarray(history.Fy),
            "h_central": np.asarray(history.hc),
            "h_minimum": np.asarray(history.hmin),
            "residual": np.asarray(history.residual),
            "x_shift": np.asarray(history.x_shift),
            "n_iter_p0": np.asarray(history.n_iter_p0),
            "n_iter_pV": np.asarray(history.n_iter_pV),
            "converged": np.asarray(history.converged),
        }

        for key, array in data_map.items():
            self._scalar_buffer[key].append(array)

        if len(self._scalar_buffer["time"]) >= SCALAR_FLUSH_EVERY:
            self._write_scalars()

    def _write_scalars(self):
        """Writes all buffered scalar chunks to HDF5 in one open/resize/flush
        transaction. Scalar rows stay append-ordered (chunk order), so snapshot
        alignment via the time dataset is unaffected by the buffering."""
        chunk_len = sum(len(chunk) for chunk in self._scalar_buffer["time"])
        if chunk_len == 0:
            return

        with h5py.File(self.filename, "a") as f:
            for key, chunks in self._scalar_buffer.items():
                dset = f[key]
                assert isinstance(dset, h5py.Dataset)  # narrow h5py's f[key] union
                current_len = dset.shape[0]
                dset.resize(current_len + chunk_len, axis=0)
                dset[current_len:] = np.concatenate(chunks)
            f.flush()

        for key in self._scalar_buffer:
            self._scalar_buffer[key] = []

    def finalize(self):
        """Drains any buffered scalar chunks (call once at the end of a run)."""
        self._write_scalars()

    def record_grids(self, p_snap, h_snap):
        p_snap = np.asarray(p_snap)
        h_snap = np.asarray(h_snap)

        with h5py.File(self.filename, "a") as f:
            for key, array in [("p_snapshots", p_snap), ("h_snapshots", h_snap)]:
                dset = f[key]
                assert isinstance(dset, h5py.Dataset)  # narrow h5py's f[key] union
                current_len = dset.shape[0]
                dset.resize(current_len + 1, axis=0)
                # Expand dims to (1, N, N) for stacking on axis 0
                dset[current_len:] = array[np.newaxis, ...]
            f.flush()
