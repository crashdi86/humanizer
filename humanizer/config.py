"""Paths and tunables. Everything lives under ~/.humanizer unless overridden."""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("HUMANIZER_HOME", Path.home() / ".humanizer"))
DB_PATH = DATA_DIR / "humanizer.db"
REPORT_DIR = DATA_DIR / "reports"
MODEL_DIR = DATA_DIR / "models"

# Static-embedding model used for KB retrieval and meaning-preservation checks.
EMBED_MODEL = os.environ.get("HUMANIZER_EMBED_MODEL", "minishlab/potion-base-8M")

# Small local LM for the perplexity / curvature oracle. Two models of the same
# family give a Binoculars-style ratio; one model alone gives plain perplexity.
ORACLE_MODEL = os.environ.get("HUMANIZER_ORACLE_MODEL", "mlx-community/Qwen3-0.6B-4bit")
ORACLE_OBSERVER = os.environ.get("HUMANIZER_ORACLE_OBSERVER", "")  # optional 2nd model

CONTENT_TYPES = (
    "blog",
    "email",
    "linkedin",
    "newsletter",
    "proposal",
    "docs",
    "generic",
)

# Severity ordering used for ranking findings in reports.
SEVERITY_RANK = {"critical": 3, "high": 2, "medium": 1, "low": 0}


def ensure_dirs() -> None:
    for d in (DATA_DIR, REPORT_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
