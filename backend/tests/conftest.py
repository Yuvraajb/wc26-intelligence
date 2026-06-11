"""Shared fixtures: a synthetic international-football universe.

Twelve teams with known latent strengths play ~1500 matches over a decade;
goals are Poisson in the strength difference. Every unit test runs against
this world, so the suite needs no downloads and no trained artifacts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from worldcup import config

TEAMS = [f"Team{c}" for c in "ABCDEFGHIJKL"]
STRENGTH = {t: 0.55 - 0.1 * i for i, t in enumerate(TEAMS)}  # TeamA strongest


def _synthetic_matches(n: int = 1500, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    date = pd.Timestamp("2000-01-15")
    for k in range(n):
        home, away = rng.choice(TEAMS, size=2, replace=False)
        neutral = bool(rng.random() < 0.25)
        adv = 0.0 if neutral else 0.3
        lam_h = np.exp(0.1 + adv + STRENGTH[home] - STRENGTH[away])
        lam_a = np.exp(0.1 + STRENGTH[away] - STRENGTH[home])
        tournament = rng.choice(["Friendly", "FIFA World Cup qualification", "FIFA World Cup"])
        rows.append(
            {
                "date": date,
                "home_team": home,
                "away_team": away,
                "home_score": int(rng.poisson(lam_h)),
                "away_score": int(rng.poisson(lam_a)),
                "tournament": str(tournament),
                "neutral": neutral,
            }
        )
        if k % 2:
            date += pd.Timedelta(days=2)
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df["importance_cat"] = df["tournament"].map(config.classify_tournament)
    df["outcome"] = np.select(
        [df.home_score > df.away_score, df.home_score < df.away_score], [0, 2], default=1
    )
    return df


@pytest.fixture(scope="session")
def matches() -> pd.DataFrame:
    return _synthetic_matches()
