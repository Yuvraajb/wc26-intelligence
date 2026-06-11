"""Stacking meta-model: XGBoost + LightGBM + CatBoost + Bayesian + GNN + Elo.

Holdout stacking with strictly chronological windows (no shuffled CV — match
prediction is a time-series problem):

    core window  -> fit every base model
    meta window  -> base models predict; meta-learner trains on their probs
    test window  -> base models refit on core+meta; meta-learner combines

The meta-learner is a multinomial logistic regression over the stacked class
probabilities plus the raw Elo expectation — it learns *when to trust which
model*.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

log = logging.getLogger(__name__)

META_BASE_MODELS = ["xgb", "lgbm", "catboost", "bayesian", "gnn"]


def stack_features(probas: dict[str, np.ndarray], elo_expected: np.ndarray) -> np.ndarray:
    """Concatenate base-model class probabilities + Elo expectation."""
    cols = [probas[name] for name in META_BASE_MODELS]
    cols.append(elo_expected.reshape(-1, 1))
    return np.hstack(cols)


class StackingEnsemble:
    def __init__(self) -> None:
        self.meta = LogisticRegression(C=1.0, max_iter=3000)

    def fit(self, probas: dict[str, np.ndarray], elo_expected: np.ndarray, y: np.ndarray) -> "StackingEnsemble":
        X = stack_features(probas, elo_expected)
        self.meta.fit(X, y)
        log.info("meta-model fitted on %d rows, %d stacked features", *X.shape)
        return self

    def predict_proba(self, probas: dict[str, np.ndarray], elo_expected: np.ndarray) -> np.ndarray:
        return self.meta.predict_proba(stack_features(probas, elo_expected))

    def weights_summary(self) -> dict:
        """Aggregate |coef| per base model — a rough 'who does the meta trust' view."""
        coefs = np.abs(self.meta.coef_)  # (3, n_features)
        out = {}
        for k, name in enumerate(META_BASE_MODELS):
            out[name] = float(coefs[:, 3 * k : 3 * (k + 1)].sum())
        out["elo"] = float(coefs[:, -1].sum())
        total = sum(out.values())
        return {k: v / total for k, v in out.items()}
