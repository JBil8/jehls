import h5py
import numpy as np
from numpy import testing as npt

from config import GridConfig, PhysicsConfig
from src.state import ChunkHistory
from src.utils.io import SCALAR_FLUSH_EVERY, StateRecorder


def _make_recorder(tmp_path, N=16):
    return StateRecorder(
        filename=str(tmp_path / "data.h5"),
        grid_cfg=GridConfig(N=N, L=1.0),
        phys_cfg=PhysicsConfig(),
    )


def _chunk_history(index, size=4):
    t = index * size + np.arange(size, dtype=float)
    return ChunkHistory(
        D=t,
        V=-t,
        Fx=t * 0.0,
        Fy=t * 0.0,
        residual=t * 0.0 + 1e-7,
        t=t,
        Force=t * 0.0 + 2.0,
        hc=t * 0.0 + 0.1,
        hmin=t * 0.0 + 0.05,
        x_shift=t * 0.0,
        n_iter_p0=np.full(size, 9.0),
        n_iter_pV=np.full(size, 8.0),
        converged=np.ones(size),
    )


def test_scalar_buffering_and_finalize(tmp_path):
    """Scalars accumulate in host memory and land in HDF5 in chunk order."""
    recorder = _make_recorder(tmp_path)

    # Below the flush threshold: nothing written yet
    for i in range(SCALAR_FLUSH_EVERY - 1):
        recorder.record_scalars(_chunk_history(i))
    with h5py.File(recorder.filename, "r") as f:
        assert f["time"].shape[0] == 0
        assert f.attrs["schema_version"] == "1"
        assert f.attrs["jax_version"]
        assert "git_sha" in f.attrs

    # Crossing the threshold writes all buffered chunks in one transaction
    recorder.record_scalars(_chunk_history(SCALAR_FLUSH_EVERY - 1))
    total = SCALAR_FLUSH_EVERY * 4
    with h5py.File(recorder.filename, "r") as f:
        assert f["time"].shape[0] == total
        npt.assert_allclose(f["D"][:], np.arange(total))
        npt.assert_allclose(f["V"][:], -np.arange(total))
        npt.assert_allclose(f["n_iter_p0"][:], np.full(total, 9.0))
        npt.assert_allclose(f["n_iter_pV"][:], np.full(total, 8.0))
        npt.assert_allclose(f["converged"][:], np.ones(total))

    # A partial tail stays buffered until finalize drains it
    recorder.record_scalars(_chunk_history(SCALAR_FLUSH_EVERY))
    with h5py.File(recorder.filename, "r") as f:
        assert f["time"].shape[0] == total
    recorder.finalize()
    with h5py.File(recorder.filename, "r") as f:
        assert f["time"].shape[0] == total + 4
        npt.assert_allclose(f["D"][-4:], total + np.arange(4.0))


def test_finalize_without_buffered_data(tmp_path):
    """finalize on an empty buffer must be a no-op (idempotent)."""
    recorder = _make_recorder(tmp_path)
    recorder.finalize()
    recorder.finalize()
    with h5py.File(recorder.filename, "r") as f:
        assert f["time"].shape[0] == 0


def test_grid_snapshots_independent_of_scalar_buffer(tmp_path):
    """Grid writes land immediately; scalar rows keep append order and drain
    on finalize (decoupled timeline, matched via the time dataset)."""
    N = 16
    recorder = _make_recorder(tmp_path, N=N)
    recorder.record_scalars(_chunk_history(0))

    recorder.record_grids(np.zeros((N, N)), np.ones((N, N)))

    with h5py.File(recorder.filename, "r") as f:
        assert f["p_snapshots"].shape == (1, N, N)
        assert f["h_snapshots"].shape == (1, N, N)
        # One snapshot = one chunk: appends never rewrite partial chunks
        assert f["p_snapshots"].chunks == (1, N, N)
        assert f["h_snapshots"].chunks == (1, N, N)
        assert np.all(f["h_snapshots"][0] == 1.0)
        # Scalars still buffered below the flush threshold
        assert f["time"].shape[0] == 0

    recorder.finalize()
    with h5py.File(recorder.filename, "r") as f:
        npt.assert_allclose(f["D"][:], np.arange(4.0))
