"""Stage 1 pipeline: download → clean → validate → features → validate → version.

Usage: python scripts/build_dataset.py [--force]
"""

from __future__ import annotations

import argparse
import logging

import joblib

from worldcup import config
from worldcup.data import clean, download, features, validate, versioning
from worldcup.logging_conf import setup_logging

log = logging.getLogger("build_dataset")


def main(force: bool = False) -> None:
    raw_path = download.download_results(force=force)
    download.download_shootouts(force=force)
    versioning.record("raw_results", raw_path, stage="raw")

    matches = clean.clean_matches(clean.load_raw(raw_path))
    checks = validate.validate_clean(matches)
    for c in checks:
        log.info("%s", c)
    validate.assert_valid(checks, "clean")
    versioning.snapshot("matches_clean", matches, stage="clean")

    feature_df, builder = features.build_features(matches)
    checks = validate.validate_features(feature_df)
    for c in checks:
        log.info("%s", c)
    validate.assert_valid(checks, "features")
    versioning.snapshot("features", feature_df, stage="features")

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(builder, config.ARTIFACTS_DIR / "feature_builder.joblib")
    log.info("saved feature builder state (as of %s)", builder.as_of)

    rankings = builder.rankings()
    versioning.snapshot("rankings", rankings, stage="features")
    log.info("top 10 by Elo:\n%s", rankings.head(10).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-download raw data")
    args = parser.parse_args()
    setup_logging()
    main(force=args.force)
