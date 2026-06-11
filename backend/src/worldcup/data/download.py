"""Download raw match data from the open international-results dataset."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

from worldcup import config

log = logging.getLogger(__name__)


def download_file(url: str, dest: Path, force: bool = False, retries: int = 3) -> Path:
    """Download ``url`` to ``dest`` with simple retry; skip if already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        log.info("using cached %s", dest)
        return dest
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            log.info("downloaded %s (%d bytes)", dest.name, len(resp.content))
            return dest
        except Exception as err:  # noqa: BLE001 - retry any transport error
            last_err = err
            log.warning("attempt %d/%d failed for %s: %s", attempt, retries, url, err)
            time.sleep(2 * attempt)
    raise RuntimeError(f"failed to download {url}") from last_err


def download_results(force: bool = False) -> Path:
    return download_file(config.RESULTS_URL, config.RAW_DIR / "results.csv", force=force)


def download_shootouts(force: bool = False) -> Path:
    return download_file(config.SHOOTOUTS_URL, config.RAW_DIR / "shootouts.csv", force=force)
