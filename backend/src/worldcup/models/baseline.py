"""Baseline predictors: pure-Elo and regularized logistic regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from worldcup import config


class EloBaseline:
    """Outcome probabilities from the Elo expectation alone.

    A one-feature multinomial logistic regression on the Elo win expectation —
    the floor every learned model must beat.
    """

    def __init__(self) -> None:
        self.model = LogisticRegression(max_iter=1000)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "EloBaseline":
        self.model.fit(X[["elo_expected_home"]], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[["elo_expected_home"]])


def make_logreg() -> Pipeline:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=2000),
    )


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[config.FEATURE_COLUMNS]
