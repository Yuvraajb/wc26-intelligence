"""Match prediction: ensemble + per-model probs, Bayesian CIs, SHAP explanation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from worldcup import config
from worldcup.api.monitoring import PREDICTIONS
from worldcup.api.schemas import PredictRequest
from worldcup.api.store import get_store
from worldcup.bundle import UnknownTeamError

router = APIRouter(prefix="/api", tags=["predict"])


@router.post("/predict")
def predict(req: PredictRequest):
    store = get_store()
    if req.importance not in config.IMPORTANCE_ORD:
        raise HTTPException(422, f"importance must be one of {sorted(config.IMPORTANCE_ORD)}")
    try:
        result = store.bundle.predict_match(
            req.home_team, req.away_team, neutral=req.neutral, importance_cat=req.importance
        )
    except UnknownTeamError as err:
        raise HTTPException(404, str(err)) from err

    # SHAP explanation for the home-orientation feature row (XGBoost component)
    row = pd.DataFrame([result["features"]])[config.FEATURE_COLUMNS]
    sv = store.explainer.shap_values(row)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv  # (1, feat, 3)
    contributions = [
        {
            "feature": feat,
            "value": float(row.iloc[0, k]),
            "shap": {cls: float(sv[0, k, c]) for c, cls in enumerate(config.CLASSES)},
        }
        for k, feat in enumerate(config.FEATURE_COLUMNS)
    ]
    contributions.sort(key=lambda c: -abs(c["shap"]["home_win"]))
    result["shap"] = contributions
    result["classes"] = config.CLASSES
    PREDICTIONS.labels("match").inc()
    return result
