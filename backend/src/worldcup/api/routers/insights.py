"""Model intelligence endpoints: metrics, calibration, SHAP, graph, embeddings, Bayesian."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from worldcup.api.store import get_store

router = APIRouter(prefix="/api", tags=["insights"])


def _artifact(name: str):
    store = get_store()
    if name not in store.artifacts:
        raise HTTPException(404, f"artifact '{name}' not built; run the training pipeline")
    return store.artifacts[name]


@router.get("/models/metrics")
def model_metrics():
    return _artifact("metrics")


@router.get("/models/calibration")
def calibration():
    return _artifact("calibration")


@router.get("/shap/global")
def shap_global():
    return _artifact("shap_summary")


@router.get("/graph")
def graph():
    return _artifact("graph")


@router.get("/embeddings")
def embeddings():
    return _artifact("embeddings")


@router.get("/influence")
def influence():
    return _artifact("influence")


@router.get("/bayesian/posteriors")
def bayesian_posteriors():
    return _artifact("bayesian_posteriors")


@router.get("/bayesian/updates")
def bayesian_updates():
    return _artifact("bayesian_updates")
