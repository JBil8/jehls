"""Tests for the inverse-design optimization loop (MLflow logging mocked)."""

import contextlib

import jax.numpy as jnp
import pytest

import optimization.runner as runner
from src.state import ChunkHistory


def _fake_loss(params):
    """Quadratic toy loss with a full-length history tuple."""
    loss = sum(value**2 for value in params.values())
    history = tuple(jnp.zeros(3) for _ in ChunkHistory._fields)
    return loss, history


@pytest.fixture
def mocked_mlflow(monkeypatch, tmp_path):
    """Run the loop from a scratch directory with MLflow side effects removed."""
    monkeypatch.chdir(tmp_path)
    metric_records = []
    param_records = []
    monkeypatch.setattr(runner.mlflow, "set_experiment", lambda *a, **k: None)
    monkeypatch.setattr(runner.mlflow, "start_run", contextlib.nullcontext)
    monkeypatch.setattr(
        runner.mlflow, "log_params", lambda params: param_records.append(params)
    )
    monkeypatch.setattr(
        runner.mlflow,
        "log_metrics",
        lambda metrics, step: metric_records.append((step, metrics)),
    )
    monkeypatch.setattr(runner.mlflow, "log_artifact", lambda *a, **k: None)
    return metric_records, param_records


def test_run_single_seed_optimization_updates_params(mocked_mlflow, tmp_path):
    metric_records, param_records = mocked_mlflow
    bounds = {"a": (0.0, 1.0), "b": (-1.0, 1.0)}

    params, loss = runner.run_single_seed_optimization(
        _fake_loss, bounds, num_steps=3, lr=1e-2
    )

    assert set(params) == {"a", "b"}
    assert bool(jnp.isfinite(loss))
    # One metric record per optimizer step, with the residual summary present.
    assert [step for step, _ in metric_records] == [0, 1, 2]
    assert "resid_max" in metric_records[0][1]
    assert param_records == [{"lr": 1e-2, "num_steps": 3}]
    # History artifacts are written to a scratch file and cleaned up again.
    assert not list(tmp_path.glob("step_*_history.npz"))


def test_run_single_seed_optimization_logs_extra_params(mocked_mlflow):
    _, param_records = mocked_mlflow

    runner.run_single_seed_optimization(
        _fake_loss,
        {"a": (0.0, 1.0)},
        num_steps=1,
        lr=1e-2,
        extra_params={"N": 64},
    )

    assert param_records == [{"lr": 1e-2, "num_steps": 1}, {"N": 64}]
