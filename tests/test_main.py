"""End-to-end smoke tests for the simulation entry point.

``main()`` redirects file descriptors and installs a JAX profiler, so it is
exercised in a subprocess: that keeps the parent pytest process' streams and
device state untouched while still covering the CLI -> init -> chunk-loop ->
HDF5 path.
"""

import os
import subprocess
import sys
from pathlib import Path

import h5py

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_main(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("JAX_ENABLE_X64", None)  # main.py must set the precision itself
    env["JAX_PLATFORM_NAME"] = "cpu"
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_main_smoke_writes_run_outputs(tmp_path):
    result = _run_main(
        "--scenario",
        "impact",
        "--N",
        "32",
        "--NT_ini",
        "4",
        "--NT_total",
        "2",
        "--chunk_size",
        "1",
        "--grid_save_interval",
        "1",
        "--count_iterations",
        "True",
        "--base_dir",
        str(tmp_path),
    )
    assert result.returncode == 0, result.stderr

    data_files = list(tmp_path.rglob("data.h5"))
    assert len(data_files) == 1
    run_dir = data_files[0].parent
    assert (run_dir / "config.txt").exists()
    assert (run_dir / "run.out").exists()

    with h5py.File(data_files[0], "r") as f:
        assert f["time"].shape == (2,)
        assert f["p_snapshots"].shape == (2, 32, 32)
        assert f["h_snapshots"].shape == (2, 32, 32)
        # Diagnostic lanes are recorded (forward-only run).
        assert (f["n_iter_p0"][()] >= 0).all()
        assert (f["n_iter_pV"][()] >= 0).all()
        assert "git_sha" in f.attrs
        assert "sim_tolerance" in f.attrs


def test_main_rejects_cavitation_with_split_scheme_before_setup(tmp_path):
    result = _run_main(
        "--scenario",
        "tribology",
        "--scheme",
        "load_control",
        "--use_cavitation",
        "True",
        "--N",
        "16",
        "--base_dir",
        str(tmp_path),
    )
    assert result.returncode != 0
    assert "Cavitation" in result.stderr
    # The incompatibility is caught before the run directory is created.
    assert not list(tmp_path.rglob("data.h5"))
