"""External detector adapters — disabled unless a key is present.

The local build never calls these. The interface exists so that a single
high-stakes piece can be checked against real ground truth without redesigning
anything, and so results are cached by text hash (spec §6.4: verification only,
never inside the loop).

Set PANGRAM_API_KEY or WINSTON_API_KEY to enable. Note the spec's §12.3 caveat:
review each provider's terms before using their API to evaluate rewritten text.
"""

from __future__ import annotations

import os

from humanizer.db import connect, dumps, now


def enabled() -> dict[str, bool]:
    return {
        "pangram": bool(os.environ.get("PANGRAM_API_KEY")),
        "winston": bool(os.environ.get("WINSTON_API_KEY")),
    }


def cached(text_hash: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT detector, score, cost_cents, created_at FROM detector_runs WHERE text_hash=?",
            (text_hash,),
        ).fetchall()
    return [dict(r) for r in rows]


def record(text_hash: str, detector: str, score: float, raw: dict, cost_cents: float = 0.0) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO detector_runs (text_hash, detector, score, raw_response, cost_cents, created_at)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(text_hash, detector) DO UPDATE SET
                 score=excluded.score, raw_response=excluded.raw_response""",
            (text_hash, detector, score, dumps(raw), cost_cents, now()),
        )


def status() -> dict:
    active = enabled()
    return {
        "configured": [k for k, v in active.items() if v],
        "note": (
            "No external detector is configured, so every score in this tool is local. "
            "Local scores approximate the statistical basis of commercial classifiers; they are "
            "not equivalent to a Pangram or Winston result. For a high-stakes piece, check it "
            "manually against a real detector before publishing."
            if not any(active.values())
            else "External detectors configured. They run only on final verification, never in the rewrite loop."
        ),
    }
