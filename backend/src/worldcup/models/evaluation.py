"""Shared evaluation: proper scoring rules and calibration diagnostics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from worldcup import config


def brier_multiclass(y_true: np.ndarray, proba: np.ndarray) -> float:
    onehot = np.eye(proba.shape[1])[y_true]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """ECE on the max-probability prediction."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.mean()) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    proba = np.clip(proba, 1e-9, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    return {
        "accuracy": float(accuracy_score(y_true, proba.argmax(axis=1))),
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1, 2])),
        "brier": brier_multiclass(np.asarray(y_true), proba),
        "ece": expected_calibration_error(np.asarray(y_true), proba),
    }


def calibration_curves(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> dict:
    """Per-class reliability curves (predicted prob vs empirical frequency)."""
    out = {}
    y = np.asarray(y_true)
    edges = np.linspace(0, 1, n_bins + 1)
    for idx, cls in enumerate(config.CLASSES):
        p = proba[:, idx]
        hit = (y == idx).astype(float)
        points = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
            if mask.sum() < 10:
                continue
            points.append(
                {
                    "predicted": float(p[mask].mean()),
                    "observed": float(hit[mask].mean()),
                    "count": int(mask.sum()),
                }
            )
        out[cls] = points
    return out
