"""Central configuration: paths, data sources, Elo and split parameters."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("WORLDCUP_DATA", BACKEND_DIR / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = Path(os.environ.get("WORLDCUP_ARTIFACTS", BACKEND_DIR / "artifacts"))
CONFIGS_DIR = BACKEND_DIR / "configs"
MANIFEST_PATH = DATA_DIR / "manifest.json"

# Open dataset: every international football match since 1872 (CC0).
# https://github.com/martj42/international_results
RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
SHOOTOUTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"

# Elo warm-up starts well before the training window so ratings are
# converged by the time we emit feature rows.
ELO_START_DATE = "1920-01-01"
TRAIN_START = "1994-01-01"
TEST_START = "2023-01-01"

MIN_TEAM_MATCHES = 10  # both teams need this much history before a row is emitted

ELO_BASE = 1500.0
ELO_HOME_ADV = 80.0  # rating bonus for a true (non-neutral) home side

# Elo K-factor by match importance.
IMPORTANCE_K = {
    "world_cup": 60.0,
    "continental": 50.0,
    "wc_qualifier": 40.0,
    "continental_qualifier": 30.0,
    "nations_league": 30.0,
    "minor": 25.0,
    "friendly": 20.0,
}

# Ordinal encoding of importance used as a model feature.
IMPORTANCE_ORD = {
    "friendly": 0,
    "minor": 1,
    "continental_qualifier": 2,
    "nations_league": 2,
    "wc_qualifier": 3,
    "continental": 4,
    "world_cup": 5,
}

CLASSES = ["home_win", "draw", "away_win"]

FEATURE_COLUMNS = [
    "elo_home",
    "elo_away",
    "elo_diff",
    "elo_expected_home",
    "form_pts5_home",
    "form_pts5_away",
    "form_gf5_home",
    "form_gf5_away",
    "form_ga5_home",
    "form_ga5_away",
    "goal_diff10_home",
    "goal_diff10_away",
    "win_rate10_home",
    "win_rate10_away",
    "days_since_home",
    "days_since_away",
    "log_matches_home",
    "log_matches_away",
    "h2h_home_win_rate",
    "h2h_draw_rate",
    "h2h_matches",
    "importance",
    "is_home_advantage",
]


def classify_tournament(name: str) -> str:
    """Map a raw tournament string to an importance category."""
    t = name.strip().lower()
    if t == "friendly":
        return "friendly"
    if "fifa world cup" in t:
        return "wc_qualifier" if "qualification" in t else "world_cup"
    continental_names = (
        "uefa euro",
        "copa américa",
        "copa america",
        "african cup of nations",
        "africa cup of nations",
        "afc asian cup",
        "gold cup",
        "concacaf championship",
        "oceania nations cup",
        "ofc nations cup",
        "confederations cup",
    )
    if any(c in t for c in continental_names):
        return "continental_qualifier" if "qualification" in t else "continental"
    if "nations league" in t:
        return "nations_league"
    if "qualification" in t:
        return "continental_qualifier"
    return "minor"
