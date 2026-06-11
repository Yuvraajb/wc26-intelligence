"""Dataset validation gates run between every pipeline stage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from worldcup import config


class DataValidationError(Exception):
    pass


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""

    def __str__(self) -> str:
        flag = "PASS" if self.passed else "FAIL"
        return f"[{flag}] {self.name}" + (f" — {self.detail}" if self.detail else "")


def validate_clean(df: pd.DataFrame, min_rows: int = 30_000) -> list[CheckResult]:
    checks = [
        CheckResult("row_count", len(df) >= min_rows, f"{len(df)} rows (min {min_rows})"),
        CheckResult("no_null_teams", not df[["home_team", "away_team"]].isna().any().any()),
        CheckResult(
            "scores_non_negative", bool((df["home_score"] >= 0).all() and (df["away_score"] >= 0).all())
        ),
        CheckResult("dates_sorted", bool(df["date"].is_monotonic_increasing)),
        CheckResult(
            "dates_in_range",
            bool(
                (df["date"] >= pd.Timestamp(config.ELO_START_DATE)).all()
                and (df["date"] <= pd.Timestamp.now() + pd.Timedelta(days=1)).all()
            ),
        ),
        CheckResult("outcome_classes", set(df["outcome"].unique()) <= {0, 1, 2}),
        CheckResult(
            "importance_known",
            bool(df["importance_cat"].isin(config.IMPORTANCE_K.keys()).all()),
        ),
        CheckResult(
            "no_self_matches", bool((df["home_team"] != df["away_team"]).all())
        ),
    ]
    return checks


def validate_features(df: pd.DataFrame, min_rows: int = 10_000) -> list[CheckResult]:
    numeric = df[config.FEATURE_COLUMNS]
    draw_share = float((df["outcome"] == 1).mean())
    checks = [
        CheckResult("row_count", len(df) >= min_rows, f"{len(df)} rows (min {min_rows})"),
        CheckResult("no_nan", not numeric.isna().any().any()),
        CheckResult("no_inf", bool(np.isfinite(numeric.to_numpy()).all())),
        CheckResult(
            "elo_in_bounds",
            bool(df["elo_home"].between(600, 2600).all() and df["elo_away"].between(600, 2600).all()),
            f"elo range [{df[['elo_home', 'elo_away']].min().min():.0f}, "
            f"{df[['elo_home', 'elo_away']].max().max():.0f}]",
        ),
        CheckResult(
            "elo_expectation_valid", bool(df["elo_expected_home"].between(0, 1).all())
        ),
        CheckResult("dates_sorted", bool(df["date"].is_monotonic_increasing)),
        CheckResult(
            "draw_share_sane", 0.05 <= draw_share <= 0.5, f"draw share {draw_share:.3f}"
        ),
        CheckResult(
            "test_window_present",
            bool((df["date"] >= pd.Timestamp(config.TEST_START)).sum() >= 500),
            f"{(df['date'] >= pd.Timestamp(config.TEST_START)).sum()} test rows",
        ),
    ]
    return checks


def assert_valid(checks: list[CheckResult], stage: str) -> None:
    failed = [c for c in checks if not c.passed]
    if failed:
        raise DataValidationError(f"{stage}: {len(failed)} checks failed: " + "; ".join(map(str, failed)))
