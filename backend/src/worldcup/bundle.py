"""ProductionBundle: everything needed to predict any matchup, serialized once.

Holds the feature builder state (Elo/form/h2h as of the last played match),
the refit tree models, the Bayesian posterior, the GNN encoder + full graph,
and the stacking meta-model. The API and the Monte Carlo simulator both go
through :meth:`predict_batch`, so there is exactly one prediction path.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from worldcup import config
from worldcup.data.features import FeatureBuilder
from worldcup.ensemble.stacking import StackingEnsemble
from worldcup.gnn.graph import TeamGraph
from worldcup.gnn.models import GNNMatchPredictor
from worldcup.gnn.train import predict_match_gnn
from worldcup.models.bayesian import BayesianPoissonModel

log = logging.getLogger(__name__)


class UnknownTeamError(KeyError):
    pass


@dataclass
class ProductionBundle:
    feature_builder: FeatureBuilder
    models: dict  # {"xgb": ..., "lgbm": ..., "catboost": ...} refit on all data
    bayesian: BayesianPoissonModel
    gnn_model: GNNMatchPredictor
    graph: TeamGraph
    ensemble: StackingEnsemble
    test_metrics: dict
    trained_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # ----------------------------------------------------------------- helpers

    def known_teams(self) -> list[str]:
        return sorted(self.feature_builder.teams.keys())

    def _check_team(self, team: str) -> None:
        if team not in self.feature_builder.teams:
            close = [t for t in self.feature_builder.teams if team.lower() in t.lower()][:3]
            hint = f" Did you mean: {close}?" if close else ""
            raise UnknownTeamError(f"unknown team '{team}'.{hint}")

    def _feature_frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        date = pd.Timestamp(self.feature_builder.as_of) + pd.Timedelta(days=7)
        feats = [
            self.feature_builder.features_for(
                r.home_team, r.away_team, date, r.importance_cat, bool(r.neutral)
            )
            for r in rows.itertuples(index=False)
        ]
        out = pd.DataFrame(feats)
        for col in ("home_team", "away_team", "neutral", "importance_cat"):
            out[col] = rows[col].to_numpy()
        return out

    # -------------------------------------------------------------- prediction

    def predict_batch(self, rows: pd.DataFrame, per_model: bool = False) -> dict:
        """Ensemble probabilities for a frame of (home_team, away_team, neutral, importance_cat)."""
        for team in pd.concat([rows["home_team"], rows["away_team"]]).unique():
            self._check_team(str(team))
        feats = self._feature_frame(rows)
        X = feats[config.FEATURE_COLUMNS]
        probas = {name: model.predict_proba(X) for name, model in self.models.items()}
        probas["bayesian"] = self.bayesian.predict_proba_batch(feats)
        probas["gnn"] = predict_match_gnn(self.gnn_model, self.graph, feats)
        ens = self.ensemble.predict_proba(probas, feats["elo_expected_home"].to_numpy())
        result = {"ensemble": ens, "features": feats}
        if per_model:
            result["per_model"] = probas
        return result

    def predict_match(self, home: str, away: str, neutral: bool = True, importance_cat: str = "world_cup") -> dict:
        """Single-match prediction with per-model breakdown and Bayesian CIs.

        Neutral-venue predictions are symmetrized: the model is asked both
        (home, away) and (away, home) and the answers averaged, removing the
        residual first-listed bias learned from the data.
        """
        rows = pd.DataFrame(
            [
                {"home_team": home, "away_team": away, "neutral": neutral, "importance_cat": importance_cat},
                {"home_team": away, "away_team": home, "neutral": neutral, "importance_cat": importance_cat},
            ]
        )
        out = self.predict_batch(rows, per_model=True)

        def symmetrize(p: np.ndarray) -> np.ndarray:
            if not neutral:
                return p[0]
            return (p[0] + p[1][::-1]) / 2.0

        per_model = {name: symmetrize(p).tolist() for name, p in out["per_model"].items()}
        ensemble = symmetrize(out["ensemble"])
        uncertainty = self.bayesian.predict_with_uncertainty(home, away, neutral)
        grid = self.bayesian.score_grid(home, away, neutral, max_goals=6)
        return {
            "home_team": home,
            "away_team": away,
            "neutral": neutral,
            "importance": importance_cat,
            "ensemble": ensemble.tolist(),
            "per_model": per_model,
            "bayesian_ci": uncertainty,
            "score_grid": grid.tolist(),
            "features": out["features"].iloc[0][config.FEATURE_COLUMNS].to_dict(),
        }

    def outcome_matrix(self, teams: list[str], importance_cat: str = "world_cup", hosts: tuple[str, ...] = ()) -> np.ndarray:
        """Precompute P(i beats j / draw / j beats i) for every ordered pair.

        Used by the Monte Carlo simulator: index [i, j] gives the outcome
        distribution when i is listed first. Host nations get home advantage.
        """
        n = len(teams)
        pairs = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                neutral = teams[i] not in hosts
                pairs.append(
                    {
                        "home_team": teams[i],
                        "away_team": teams[j],
                        "neutral": neutral,
                        "importance_cat": importance_cat,
                    }
                )
        ens = self.predict_batch(pd.DataFrame(pairs))["ensemble"]
        mat = np.zeros((n, n, 3))
        k = 0
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                mat[i, j] = ens[k]
                k += 1
        # symmetrize true-neutral pairings: average i-vs-j with reversed j-vs-i
        for i in range(n):
            for j in range(i + 1, n):
                if teams[i] not in hosts and teams[j] not in hosts:
                    avg = (mat[i, j] + mat[j, i][::-1]) / 2.0
                    mat[i, j] = avg
                    mat[j, i] = avg[::-1]
        return mat
