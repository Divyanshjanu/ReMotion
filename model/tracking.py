"""
ReMotion - experiment tracking with MLflow.

Every training / evaluation script calls track(...) at the end: parameters, metrics,
the git commit and the report files are stored as one MLflow run, so any number in
the report can be traced back to the exact code and settings that produced it.

    mlflow ui --backend-store-uri sqlite:///mlflow.db     # then open http://127.0.0.1:5000
Store location: MLFLOW_TRACKING_URI (default sqlite:///mlflow.db in the ReMotion folder).
If MLflow is not installed (for example on the Raspberry Pi) tracking is skipped quietly.
"""
import os
import subprocess
from pathlib import Path

DEFAULT_URI = "sqlite:///mlflow.db"


def git_commit():
    # Inside a Docker image there is no .git folder: the build passes the commit in GIT_COMMIT
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"][:7]
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        return (out.stdout.strip() or "unknown") + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def flat(values, prefix=""):
    """Nested dicts -> flat {'a.b': value}, keeping only numbers (MLflow metrics are numbers)."""
    out = {}
    for key, value in (values or {}).items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flat(value, f"{name}."))
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
            out[name] = float(value)
    return out


def track(experiment, run_name, params=None, metrics=None, artifacts=(), tags=None):
    """Log one run. Returns the run id, or None if MLflow is not available."""
    try:
        import mlflow
    except ImportError:
        print("(MLflow not installed: run not tracked)")
        return None
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        platform = {"platform": os.environ["REMOTION_PLATFORM"]} if os.environ.get("REMOTION_PLATFORM") else {}
        mlflow.set_tags({"git_commit": git_commit(), **platform, **(tags or {})})
        if params:
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        if metrics:
            mlflow.log_metrics(flat(metrics))
        for path in artifacts:
            if Path(path).exists():
                mlflow.log_artifact(str(path))
        print(f"MLflow run {run.info.run_id} in experiment '{experiment}'")
        return run.info.run_id
