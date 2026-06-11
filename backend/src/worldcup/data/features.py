"""Leakage-free feature engineering over the chronological match stream.

The :class:`FeatureBuilder` is the single source of truth for features. It is
used in two places:

1. Dataset construction — replay history in date order, emitting each match's
   feature row *before* updating team state with that match's result.
2. Inference — after replaying all history, the retained state featurizes
   hypothetical matchups (e.g. every pairing in a simulated World Cup).
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from worldcup import config

log = logging.getLogger(__name__)

FORM_WINDOW = 5
LONG_WINDOW = 10
H2H_WINDOW = 10
MAX_REST_DAYS = 365.0


@dataclass
class TeamState:
    """Mutable per-team rating and rolling-form state."""

    elo: float = config.ELO_BASE
    matches: int = 0
    # each entry: (points, goals_for, goals_against)
    recent: deque = field(default_factory=lambda: deque(maxlen=LONG_WINDOW))
    last_date: pd.Timestamp | None = None


def _points(gf: int, ga: int) -> int:
    if gf > ga:
        return 3
    if gf == ga:
        return 1
    return 0


def elo_expected(elo_a: float, elo_b: float) -> float:
    """Classic Elo expectation of side A scoring against side B."""
    return 1.0 / (1.0 + 10.0 ** (-(elo_a - elo_b) / 400.0))


class FeatureBuilder:
    """Replays matches chronologically, maintaining team state."""

    def __init__(self) -> None:
        self.teams: dict[str, TeamState] = {}
        self.h2h: dict[tuple[str, str], deque] = {}
        self.as_of: pd.Timestamp | None = None

    # ------------------------------------------------------------------ state

    def _team(self, name: str) -> TeamState:
        if name not in self.teams:
            self.teams[name] = TeamState()
        return self.teams[name]

    def _h2h_key(self, a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def _h2h_record(self, a: str, b: str) -> deque:
        key = self._h2h_key(a, b)
        if key not in self.h2h:
            self.h2h[key] = deque(maxlen=H2H_WINDOW)
        return self.h2h[key]

    # --------------------------------------------------------------- features

    def features_for(
        self,
        home: str,
        away: str,
        date: pd.Timestamp,
        importance_cat: str,
        neutral: bool,
    ) -> dict[str, float]:
        """Feature vector for a (hypothetical or real) match, from current state."""
        th, ta = self._team(home), self._team(away)
        home_adv = 0.0 if neutral else config.ELO_HOME_ADV

        def form(t: TeamState) -> tuple[float, float, float, float, float]:
            rows = list(t.recent)
            last5 = rows[-FORM_WINDOW:]
            if not rows:
                return 1.2, 1.2, 1.2, 0.0, 0.34  # league-average-ish priors
            pts5 = float(np.mean([r[0] for r in last5]))
            gf5 = float(np.mean([r[1] for r in last5]))
            ga5 = float(np.mean([r[2] for r in last5]))
            gd10 = float(np.mean([r[1] - r[2] for r in rows]))
            wr10 = float(np.mean([1.0 if r[0] == 3 else 0.0 for r in rows]))
            return pts5, gf5, ga5, gd10, wr10

        pts5_h, gf5_h, ga5_h, gd10_h, wr10_h = form(th)
        pts5_a, gf5_a, ga5_a, gd10_a, wr10_a = form(ta)

        def rest(t: TeamState) -> float:
            if t.last_date is None:
                return MAX_REST_DAYS
            return float(min((date - t.last_date).days, MAX_REST_DAYS))

        record = list(self._h2h_record(home, away))
        n_h2h = len(record)
        if n_h2h:
            first = self._h2h_key(home, away)[0]
            # results stored as outcome for `first` team: 1 win / 0.5 draw / 0 loss
            wins_first = sum(1.0 for r in record if r == 1.0)
            draws = sum(1.0 for r in record if r == 0.5)
            wins_home = wins_first if home == first else n_h2h - wins_first - draws
            h2h_home_wr = wins_home / n_h2h
            h2h_draw = draws / n_h2h
        else:
            h2h_home_wr, h2h_draw = 0.33, 0.27

        return {
            "elo_home": th.elo,
            "elo_away": ta.elo,
            "elo_diff": th.elo + home_adv - ta.elo,
            "elo_expected_home": elo_expected(th.elo + home_adv, ta.elo),
            "form_pts5_home": pts5_h,
            "form_pts5_away": pts5_a,
            "form_gf5_home": gf5_h,
            "form_gf5_away": gf5_a,
            "form_ga5_home": ga5_h,
            "form_ga5_away": ga5_a,
            "goal_diff10_home": gd10_h,
            "goal_diff10_away": gd10_a,
            "win_rate10_home": wr10_h,
            "win_rate10_away": wr10_a,
            "days_since_home": rest(th),
            "days_since_away": rest(ta),
            "log_matches_home": math.log1p(th.matches),
            "log_matches_away": math.log1p(ta.matches),
            "h2h_home_win_rate": h2h_home_wr,
            "h2h_draw_rate": h2h_draw,
            "h2h_matches": float(n_h2h),
            "importance": float(config.IMPORTANCE_ORD[importance_cat]),
            "is_home_advantage": 0.0 if neutral else 1.0,
        }

    # ----------------------------------------------------------------- update

    def update(
        self,
        home: str,
        away: str,
        home_score: int,
        away_score: int,
        date: pd.Timestamp,
        importance_cat: str,
        neutral: bool,
    ) -> None:
        """Fold one played match into team/h2h state (Elo, form, rest, h2h)."""
        th, ta = self._team(home), self._team(away)
        home_adv = 0.0 if neutral else config.ELO_HOME_ADV

        expected_home = elo_expected(th.elo + home_adv, ta.elo)
        actual_home = 1.0 if home_score > away_score else 0.5 if home_score == away_score else 0.0
        k = config.IMPORTANCE_K[importance_cat]
        margin = math.log(abs(home_score - away_score) + 1.0) + 1.0
        delta = k * margin * (actual_home - expected_home)
        th.elo += delta
        ta.elo -= delta

        th.recent.append((_points(home_score, away_score), home_score, away_score))
        ta.recent.append((_points(away_score, home_score), away_score, home_score))
        th.matches += 1
        ta.matches += 1
        th.last_date = date
        ta.last_date = date

        first = self._h2h_key(home, away)[0]
        outcome_first = actual_home if home == first else 1.0 - actual_home
        self._h2h_record(home, away).append(outcome_first)
        self.as_of = date

    # ------------------------------------------------------------------ build

    def rankings(self) -> pd.DataFrame:
        rows = [
            {
                "team": name,
                "elo": ts.elo,
                "matches": ts.matches,
                "last_match": ts.last_date.isoformat() if ts.last_date is not None else None,
                "form_pts5": float(np.mean([r[0] for r in list(ts.recent)[-FORM_WINDOW:]]))
                if ts.recent
                else None,
            }
            for name, ts in self.teams.items()
        ]
        return pd.DataFrame(rows).sort_values("elo", ascending=False).reset_index(drop=True)


def replay_builder(matches: pd.DataFrame) -> FeatureBuilder:
    """Fold a match table into a fresh builder (no feature emission)."""
    builder = FeatureBuilder()
    for m in matches.itertuples(index=False):
        builder.update(
            m.home_team, m.away_team, m.home_score, m.away_score, m.date, m.importance_cat, m.neutral
        )
    return builder


def build_features(matches: pd.DataFrame) -> tuple[pd.DataFrame, FeatureBuilder]:
    """Replay all matches; emit feature rows for the modeling window.

    Returns the feature table and the fully-updated builder (whose final state
    is the inference-time featurizer).
    """
    builder = FeatureBuilder()
    rows: list[dict] = []
    train_start = pd.Timestamp(config.TRAIN_START)

    for m in matches.itertuples(index=False):
        emit = (
            m.date >= train_start
            and builder._team(m.home_team).matches >= config.MIN_TEAM_MATCHES
            and builder._team(m.away_team).matches >= config.MIN_TEAM_MATCHES
        )
        if emit:
            feats = builder.features_for(m.home_team, m.away_team, m.date, m.importance_cat, m.neutral)
            feats.update(
                {
                    "date": m.date,
                    "home_team": m.home_team,
                    "away_team": m.away_team,
                    "home_score": m.home_score,
                    "away_score": m.away_score,
                    "tournament": m.tournament,
                    "importance_cat": m.importance_cat,
                    "neutral": m.neutral,
                    "outcome": m.outcome,
                }
            )
            rows.append(feats)
        builder.update(
            m.home_team, m.away_team, m.home_score, m.away_score, m.date, m.importance_cat, m.neutral
        )

    features = pd.DataFrame(rows)
    log.info(
        "feature table: %d rows, %d teams tracked, as of %s",
        len(features),
        len(builder.teams),
        builder.as_of,
    )
    return features, builder
