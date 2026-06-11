import pandas as pd
import pytest

from worldcup.data import validate
from worldcup.data.clean import clean_matches


def test_clean_drops_bad_rows(matches):
    raw = matches.copy()
    raw.loc[0, "home_score"] = None
    cleaned = clean_matches(raw)
    assert len(cleaned) == len(raw) - 1
    assert cleaned["date"].is_monotonic_increasing


def test_validate_clean_passes(matches):
    checks = validate.validate_clean(matches, min_rows=100)
    assert all(c.passed for c in checks), [str(c) for c in checks if not c.passed]


def test_validate_catches_self_match(matches):
    bad = matches.copy()
    bad.loc[bad.index[0], "away_team"] = bad.loc[bad.index[0], "home_team"]
    checks = validate.validate_clean(bad, min_rows=100)
    assert any(c.name == "no_self_matches" and not c.passed for c in checks)


def test_assert_valid_raises():
    failing = [validate.CheckResult("x", False, "boom")]
    with pytest.raises(validate.DataValidationError):
        validate.assert_valid(failing, "unit")


def test_validate_features_flags_nan(matches):
    from worldcup.data.features import build_features

    df, _ = build_features(matches)
    df.loc[df.index[0], "elo_home"] = float("nan")
    checks = validate.validate_features(df, min_rows=10)
    assert any(c.name == "no_nan" and not c.passed for c in checks)


def test_manifest_roundtrip(tmp_path, matches, monkeypatch):
    from worldcup import config
    from worldcup.data import versioning

    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    path = versioning.snapshot("unit_test", matches.head(50), stage="test")
    assert path.exists()
    manifest = pd.read_json(config.MANIFEST_PATH)
    entry = manifest["datasets"]["unit_test"]
    assert entry["rows"] == 50
    assert len(entry["sha256"]) == 64
