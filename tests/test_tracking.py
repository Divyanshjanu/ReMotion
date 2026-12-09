import pytest

from model.tracking import flat, track


def test_flat_keeps_numbers_only():
    assert flat({"a": 1, "b": {"c": 0.5, "d": "x"}, "e": True, "f": float("nan")}) == {"a": 1.0, "b.c": 0.5}


def test_track_writes_a_run(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'm.db'}")
    report = tmp_path / "r.md"
    report.write_text("hello")
    run_id = track("test-exp", "unit", params={"epochs": 3}, metrics={"x": {"auc": 0.8}}, artifacts=[report])
    run = mlflow.get_run(run_id)
    assert run.data.metrics["x.auc"] == 0.8 and run.data.params["epochs"] == "3"
    assert "git_commit" in run.data.tags
