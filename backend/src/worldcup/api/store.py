"""Singleton model store: loads the production bundle + artifacts once."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import joblib

from worldcup import config

log = logging.getLogger(__name__)

ARTIFACT_FILES = [
    "metrics",
    "calibration",
    "shap_summary",
    "embeddings",
    "graph",
    "influence",
    "bayesian_updates",
    "bayesian_posteriors",
    "simulation_latest",
]


class ModelStore:
    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.dir = artifacts_dir or config.ARTIFACTS_DIR
        self.bundle = joblib.load(self.dir / "model_bundle.joblib")
        self.artifacts: dict[str, dict] = {}
        for name in ARTIFACT_FILES:
            path = self.dir / f"{name}.json"
            if path.exists():
                self.artifacts[name] = json.loads(path.read_text())
        self._explainer = None
        self._simulator = None
        log.info(
            "model store ready: bundle trained %s, %d artifacts",
            self.bundle.trained_at,
            len(self.artifacts),
        )

    @property
    def explainer(self):
        if self._explainer is None:
            import shap

            self._explainer = shap.TreeExplainer(self.bundle.models["xgb"])
        return self._explainer

    @property
    def simulator(self):
        if self._simulator is None:
            from worldcup.simulation.engine import TournamentSimulator

            cfg = json.loads((config.CONFIGS_DIR / "worldcup_2026.json").read_text())
            self._simulator = TournamentSimulator(self.bundle, cfg)
        return self._simulator


@lru_cache(maxsize=1)
def get_store() -> ModelStore:
    return ModelStore()
