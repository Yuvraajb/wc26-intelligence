"""Lightweight content-addressed data versioning via a JSON manifest.

Every pipeline output is hashed (SHA-256) and recorded with row counts and
timestamps, so any artifact can be traced back to the exact bytes that
produced it — a DVC-style audit trail without extra tooling.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from worldcup import config


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest() -> dict:
    if config.MANIFEST_PATH.exists():
        return json.loads(config.MANIFEST_PATH.read_text())
    return {"datasets": {}}


def record(name: str, path: Path, stage: str, df: pd.DataFrame | None = None) -> dict:
    """Hash ``path`` and record it in the manifest under ``name``."""
    manifest = _load_manifest()
    entry = {
        "path": str(path.relative_to(config.BACKEND_DIR)) if path.is_relative_to(config.BACKEND_DIR) else str(path),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "rows": int(len(df)) if df is not None else None,
        "columns": list(df.columns) if df is not None else None,
        "stage": stage,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest["datasets"][name] = entry
    config.MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    return entry


def snapshot(name: str, df: pd.DataFrame, stage: str) -> Path:
    """Write ``df`` to processed parquet and record it in the manifest."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = config.PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    record(name, path, stage, df)
    return path
