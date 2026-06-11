"""Tree ensembles (RF, XGBoost, LightGBM, CatBoost) with Optuna tuning."""

from __future__ import annotations

import logging

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

log = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_STATE = 42


def make_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=20,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def make_xgb(**overrides) -> XGBClassifier:
    params = dict(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    params.update(overrides)
    return XGBClassifier(**params)


def make_lgbm(**overrides) -> LGBMClassifier:
    params = dict(
        n_estimators=600,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=30,
        reg_lambda=2.0,
        objective="multiclass",
        num_class=3,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbosity=-1,
    )
    params.update(overrides)
    return LGBMClassifier(**params)


def make_catboost() -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=600,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=5.0,
        loss_function="MultiClass",
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
    )


def _chrono_val_split(X: pd.DataFrame, y: np.ndarray, frac: float = 0.15):
    """Last ``frac`` of the (chronologically sorted) train set as validation."""
    cut = int(len(X) * (1 - frac))
    return X.iloc[:cut], y[:cut], X.iloc[cut:], y[cut:]


def tune_xgb(X: pd.DataFrame, y: np.ndarray, n_trials: int = 15) -> dict:
    X_tr, y_tr, X_val, y_val = _chrono_val_split(X, y)

    def objective(trial: optuna.Trial) -> float:
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 40),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        )
        model = make_xgb(**params)
        model.fit(X_tr, y_tr, verbose=False)
        return log_loss(y_val, model.predict_proba(X_val), labels=[0, 1, 2])

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("xgb tuning: best logloss %.4f with %s", study.best_value, study.best_params)
    return study.best_params


def tune_lgbm(X: pd.DataFrame, y: np.ndarray, n_trials: int = 15) -> dict:
    X_tr, y_tr, X_val, y_val = _chrono_val_split(X, y)

    def objective(trial: optuna.Trial) -> float:
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 900, step=100),
            num_leaves=trial.suggest_int("num_leaves", 15, 127),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 100),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        )
        model = make_lgbm(**params)
        model.fit(X_tr, y_tr)
        return log_loss(y_val, model.predict_proba(X_val), labels=[0, 1, 2])

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("lgbm tuning: best logloss %.4f with %s", study.best_value, study.best_params)
    return study.best_params
