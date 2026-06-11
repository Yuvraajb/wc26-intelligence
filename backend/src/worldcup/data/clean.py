"""Cleaning of the raw results dataset into a typed, deduplicated match table."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from worldcup import config

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"]


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_matches(raw: pd.DataFrame) -> pd.DataFrame:
    """Parse types, drop unplayed/duplicate rows, derive importance and outcome."""
    df = raw.copy()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"raw data missing columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_score", "away_score", "home_team", "away_team"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    for col in ("home_team", "away_team", "tournament"):
        df[col] = df[col].astype(str).str.strip()
    df["neutral"] = df["neutral"].astype(bool)

    before = len(df)
    df = df[(df["home_score"] >= 0) & (df["away_score"] >= 0)]
    df = df.drop_duplicates(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    df = df[df["date"] >= pd.Timestamp(config.ELO_START_DATE)]
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    df["importance_cat"] = df["tournament"].map(config.classify_tournament)
    df["outcome"] = 1  # draw
    df.loc[df["home_score"] > df["away_score"], "outcome"] = 0  # home win
    df.loc[df["home_score"] < df["away_score"], "outcome"] = 2  # away win

    log.info("cleaned matches: %d rows (dropped %d)", len(df), before - len(df))
    return df
