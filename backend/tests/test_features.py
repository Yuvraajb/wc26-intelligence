import pandas as pd

from worldcup import config
from worldcup.data.features import FeatureBuilder, build_features, elo_expected


def _update(builder, home, away, hs, as_, date="2005-01-01", cat="friendly", neutral=True):
    builder.update(home, away, hs, as_, pd.Timestamp(date), cat, neutral)


def test_elo_moves_toward_winner():
    b = FeatureBuilder()
    _update(b, "X", "Y", 3, 0)
    assert b.teams["X"].elo > config.ELO_BASE > b.teams["Y"].elo
    assert b.teams["X"].elo + b.teams["Y"].elo == 2 * config.ELO_BASE  # zero-sum


def test_elo_k_scales_with_importance():
    friendly, wc = FeatureBuilder(), FeatureBuilder()
    _update(friendly, "X", "Y", 1, 0, cat="friendly")
    _update(wc, "X", "Y", 1, 0, cat="world_cup")
    assert wc.teams["X"].elo > friendly.teams["X"].elo


def test_features_emitted_before_update(matches):
    """The feature row for a match must not contain that match's result."""
    b = FeatureBuilder()
    date = pd.Timestamp("2005-06-01")
    feats_before = b.features_for("P", "Q", date, "friendly", True)
    assert feats_before["elo_home"] == config.ELO_BASE
    _update(b, "P", "Q", 5, 0, "2005-06-01")
    feats_after = b.features_for("P", "Q", date, "friendly", True)
    assert feats_after["elo_home"] > feats_before["elo_home"]


def test_h2h_perspective_consistent():
    b = FeatureBuilder()
    _update(b, "Alpha", "Beta", 2, 0)
    _update(b, "Beta", "Alpha", 0, 1)  # Alpha wins again, away this time
    f = b.features_for("Alpha", "Beta", pd.Timestamp("2006-01-01"), "friendly", True)
    assert f["h2h_home_win_rate"] == 1.0
    f_rev = b.features_for("Beta", "Alpha", pd.Timestamp("2006-01-01"), "friendly", True)
    assert f_rev["h2h_home_win_rate"] == 0.0


def test_build_features_no_nans_and_chronological(matches):
    df, builder = build_features(matches)
    assert not df[config.FEATURE_COLUMNS].isna().any().any()
    assert df["date"].is_monotonic_increasing
    assert builder.as_of == matches["date"].max()


def test_elo_expected_symmetry():
    assert abs(elo_expected(1500, 1500) - 0.5) < 1e-9
    assert elo_expected(1700, 1500) + elo_expected(1500, 1700) == 1.0
