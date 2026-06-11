"""MLflow experiment tracking + model registry (sqlite-backed, registry-capable)."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager

from worldcup import config

log = logging.getLogger(__name__)

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{config.BACKEND_DIR / 'mlflow.db'}")
EXPERIMENT = "worldcup-2026"
REGISTERED_MODEL = "worldcup-ensemble"


def _mlflow():
    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


@contextmanager
def run(name: str, params: dict | None = None, tags: dict | None = None):
    """Context manager: one MLflow run per model; degrades to no-op on failure."""
    try:
        mlflow = _mlflow()
    except Exception as err:  # pragma: no cover - mlflow misconfiguration
        log.warning("mlflow unavailable (%s); tracking disabled for run %s", err, name)
        yield None
        return
    with mlflow.start_run(run_name=name, tags=tags):
        if params:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        yield mlflow


def log_metrics(mlflow, metrics: dict[str, float], prefix: str = "") -> None:
    if mlflow is None:
        return
    mlflow.log_metrics({f"{prefix}{k}": float(v) for k, v in metrics.items()})


def register_ensemble(model, metrics: dict[str, float]) -> None:
    """Log + register the stacking meta-model in the MLflow Model Registry."""
    try:
        mlflow = _mlflow()
        with mlflow.start_run(run_name="ensemble-registry"):
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
            mlflow.sklearn.log_model(
                model.meta, name="meta_model", registered_model_name=REGISTERED_MODEL
            )
        log.info("registered %s in MLflow model registry", REGISTERED_MODEL)
    except Exception as err:  # pragma: no cover
        log.warning("model registry unavailable: %s", err)
