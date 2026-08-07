"""Knowledge base writes, reads, retrieval, and baseline calibration."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

from humanizer.analysis import rules, stats
from humanizer.analysis.baselines import DEFAULTS, MIN_SAMPLES
from humanizer.db import connect, cosine_search, now, to_blob
from humanizer.kb import embed, projects
from humanizer.text import parse

CHUNK_WORDS = 180
CHUNK_OVERLAP_WORDS = 30

# Calibrating the perplexity oracle means running a local model over whole documents.
# On a 489-file knowledge base that would take many minutes for no extra accuracy, so
# a random-but-deterministic sample is enough to estimate the distribution.
ORACLE_SAMPLE = 25

# A file only needs 60 words to be worth retrieving as a voice sample (sources.MIN_WORDS),
# but needs more than that to be a stable statistical sample for baselines. Two different
# jobs, two different thresholds — the gap is reported rather than left to puzzle over.
MIN_BASELINE_WORDS = 120


def chunk(text: str) -> list[str]:
    """Chunk on paragraph boundaries, packing to ~CHUNK_WORDS with a small overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buffer: list[str] = []
    count = 0
    for para in paras:
        n = len(para.split())
        if count + n > CHUNK_WORDS and buffer:
            chunks.append("\n\n".join(buffer))
            tail = buffer[-1].split()
            carry = " ".join(tail[-CHUNK_OVERLAP_WORDS:]) if len(tail) > CHUNK_OVERLAP_WORDS else ""
            buffer = [carry] if carry else []
            count = len(carry.split())
        buffer.append(para)
        count += n
    if buffer:
        chunks.append("\n\n".join(buffer))
    return [c for c in chunks if c.strip()]


# --- exemplars --------------------------------------------------------------

def add_exemplar(
    text: str,
    content_type: str,
    *,
    title: str | None = None,
    author: str | None = None,
    quality_flag: str = "good",
    project: int | str | None = None,
) -> dict:
    project_id = projects.resolve(project)
    source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    pieces = chunk(text)
    if not pieces:
        return {"added": 0, "reason": "no content"}

    vectors = embed.encode(pieces)
    with connect() as conn:
        existing = conn.execute(
            "SELECT COUNT(*) c FROM kb_exemplars WHERE source_hash=? AND project_id=?",
            (source_hash, project_id),
        ).fetchone()["c"]
        if existing:
            return {"added": 0, "reason": "already in KB", "source_hash": source_hash}
        conn.executemany(
            """INSERT INTO kb_exemplars
               (project_id, content_type, title, author, chunk_index, chunk_text, embedding,
                quality_flag, source_hash, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    project_id, content_type, title, author, i, piece,
                    to_blob(vectors[i]), quality_flag, source_hash, now(),
                )
                for i, piece in enumerate(pieces)
            ],
        )
    return {
        "added": len(pieces),
        "content_type": content_type,
        "source_hash": source_hash,
        "project_id": project_id,
        "embedding_backend": embed.backend(),
    }


def retrieve_exemplars(
    query: str, content_type: str, k: int = 4, project: int | str | None = None
) -> list[dict]:
    project_id = projects.resolve(project)
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, title, author, chunk_text, embedding FROM kb_exemplars
               WHERE project_id=? AND content_type=? AND quality_flag!='poor'""",
            (project_id, content_type),
        ).fetchall()
        if not rows:
            # Fall back to the project's other content types rather than returning nothing,
            # but never cross into another project's voice.
            rows = conn.execute(
                """SELECT id, title, author, chunk_text, embedding FROM kb_exemplars
                   WHERE project_id=? AND quality_flag!='poor'""",
                (project_id,),
            ).fetchall()
    if not rows:
        return []
    hits = cosine_search(embed.encode_one(query), rows, k)
    return [
        {
            "id": r["id"],
            "title": r["title"],
            "author": r["author"],
            "text": r["chunk_text"],
            "score": round(s, 3),
        }
        for r, s in hits
    ]


# --- facts ------------------------------------------------------------------

def add_fact(
    statement: str,
    source: str,
    as_of_date: str | None = None,
    tags: str = "",
    project: int | str | None = None,
) -> dict:
    project_id = projects.resolve(project)
    vec = embed.encode_one(statement)
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO kb_facts
               (project_id, statement, source, as_of_date, tags, embedding, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (project_id, statement, source, as_of_date, tags, to_blob(vec), now()),
        )
        return {"id": cur.lastrowid, "statement": statement, "project_id": project_id}


def delete_fact(fact_id: int) -> dict:
    with connect() as conn:
        conn.execute("DELETE FROM kb_facts WHERE id=?", (fact_id,))
    return {"deleted": fact_id}


def retrieve_facts(query: str, k: int = 5, project: int | str | None = None) -> list[dict]:
    project_id = projects.resolve(project)
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, statement, source, as_of_date, tags, embedding FROM kb_facts
               WHERE project_id=?""",
            (project_id,),
        ).fetchall()
    if not rows:
        return []
    hits = cosine_search(embed.encode_one(query), rows, k)
    out = []
    for r, s in hits:
        stale = _is_stale(r["as_of_date"])
        out.append(
            {
                "id": r["id"],
                "statement": r["statement"],
                "source": r["source"],
                "as_of_date": r["as_of_date"],
                "tags": r["tags"],
                "score": round(s, 3),
                "stale": stale,
            }
        )
    return out


def _is_stale(as_of: str | None, months: int = 18) -> bool:
    """Facts older than `months` are surfaced with a warning, never used silently (spec §8.3)."""
    if not as_of:
        return True
    m = re.match(r"(\d{4})-?(\d{2})?", as_of)
    if not m:
        return True
    from datetime import date

    year = int(m.group(1))
    month = int(m.group(2) or 1)
    today = date.today()
    return (today.year - year) * 12 + (today.month - month) > months


def all_facts(project: int | str | None = None) -> list[dict]:
    project_id = projects.resolve(project)
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, statement, source, as_of_date, tags FROM kb_facts
               WHERE project_id=? ORDER BY id""",
            (project_id,),
        ).fetchall()
    return [dict(r) | {"stale": _is_stale(r["as_of_date"])} for r in rows]


# --- style ------------------------------------------------------------------

VALID_STYLE_KINDS = ("terminology", "banned", "tone", "pillar", "channel_rule")


def set_style(
    kind: str,
    key: str,
    value: str,
    content_type: str | None = None,
    note: str = "",
    project: int | str | None = None,
) -> dict:
    if kind not in VALID_STYLE_KINDS:
        raise ValueError(f"kind must be one of {VALID_STYLE_KINDS}")
    project_id = projects.resolve(project)
    with connect() as conn:
        # The UNIQUE index predates projects, so scope the upsert by hand.
        existing = conn.execute(
            """SELECT id FROM kb_style
               WHERE project_id=? AND kind=? AND key=? AND content_type IS ?""",
            (project_id, kind, key, content_type),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE kb_style SET value=?, note=? WHERE id=?", (value, note, existing["id"])
            )
        else:
            conn.execute(
                """INSERT INTO kb_style (project_id, kind, key, value, content_type, note, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (project_id, kind, key, value, content_type, note, now()),
            )
    return {"kind": kind, "key": key, "value": value, "content_type": content_type}


def delete_style(style_id: int) -> dict:
    with connect() as conn:
        conn.execute("DELETE FROM kb_style WHERE id=?", (style_id,))
    return {"deleted": style_id}


def get_style(
    content_type: str | None = None, project: int | str | None = None
) -> dict[str, list[dict]]:
    project_id = projects.resolve(project)
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, kind, key, value, content_type, note FROM kb_style
               WHERE project_id=? AND (content_type IS NULL OR content_type=?)
               ORDER BY kind, key""",
            (project_id, content_type),
        ).fetchall()
    out: dict[str, list[dict]] = {k: [] for k in VALID_STYLE_KINDS}
    for r in rows:
        out.setdefault(r["kind"], []).append(dict(r))
    return out


def banned_words(content_type: str | None = None, project: int | str | None = None) -> list[str]:
    return [r["key"] for r in get_style(content_type, project).get("banned", [])]


# --- baselines --------------------------------------------------------------

@dataclass
class BaselineRow:
    content_type: str
    metric: str
    mean: float
    std: float
    n: int


def recompute_baselines(include_oracle: bool = True, project: int | str | None = None) -> dict:
    """Measure human baselines from the exemplars themselves (spec §9 'quiet superpower').

    Also calibrates the perplexity oracle against your writing, which matters more than
    the rule metrics: absolute perplexity values are meaningless across domains and models,
    so "unusually predictable" only becomes a real claim once there is a human reference.
    """
    project_id = projects.resolve(project)
    with connect() as conn:
        rows = conn.execute(
            """SELECT content_type, COALESCE('f' || file_id, source_hash) doc_key,
                      chunk_index, chunk_text
               FROM kb_exemplars WHERE project_id=? AND quality_flag!='poor'
               ORDER BY content_type, doc_key, chunk_index""",
            (project_id,),
        ).fetchall()

    docs: dict[tuple[str, str], list[str]] = {}
    for r in rows:
        docs.setdefault((r["content_type"], r["doc_key"]), []).append(r["chunk_text"])

    # Deterministic subset for the expensive oracle pass — sorted keys, evenly strided.
    oracle_keys: set[tuple[str, str]] = set()
    if include_oracle:
        by_type: dict[str, list[tuple[str, str]]] = {}
        for key in sorted(docs):
            by_type.setdefault(key[0], []).append(key)
        for keys in by_type.values():
            stride = max(1, len(keys) // ORACLE_SAMPLE)
            oracle_keys.update(keys[::stride][:ORACLE_SAMPLE])

    per_type: dict[str, list[dict]] = {}
    oracle_failed = ""
    too_short = 0
    for key in sorted(docs):
        content_type, _ = key
        text = "\n\n".join(docs[key])
        doc = parse(text)
        _, _, lex = rules.scan_lexicon(doc)
        _, con = rules.scan_constructions(doc)
        m = stats.compute(doc, lex, con)
        if m.word_count < MIN_BASELINE_WORDS:
            # Short pieces are indexed for retrieval but make unstable statistical samples —
            # a 90-word note has too few sentences for a meaningful length variance.
            too_short += 1
            continue
        sample = m.to_dict()
        if key in oracle_keys and not oracle_failed:
            from humanizer.analysis import oracle as oracle_mod

            result = oracle_mod.score(text)
            if result.available:
                sample["oracle_nll"] = result.mean_nll
                sample["oracle_ratio"] = result.ratio
            else:
                oracle_failed = result.reason
        per_type.setdefault(content_type, []).append(sample)

    written: list[BaselineRow] = []
    skipped: dict[str, int] = {}
    metric_names = list(DEFAULTS["generic"].keys()) + ["oracle_nll", "oracle_ratio"]

    with connect() as conn:
        for content_type, samples in per_type.items():
            if len(samples) < MIN_SAMPLES:
                skipped[content_type] = len(samples)
                continue
            for metric in metric_names:
                values = [float(s[metric]) for s in samples if metric in s]
                if not values:
                    continue
                mean = float(np.mean(values))
                std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                conn.execute(
                    """INSERT INTO baselines
                       (project_id, content_type, metric, human_mean, human_std, n, updated_at)
                       VALUES (?,?,?,?,?,?,?)
                       ON CONFLICT(project_id, content_type, metric) DO UPDATE SET
                         human_mean=excluded.human_mean, human_std=excluded.human_std,
                         n=excluded.n, updated_at=excluded.updated_at""",
                    (project_id, content_type, metric, mean, std, len(values), now()),
                )
                written.append(BaselineRow(content_type, metric, mean, std, len(values)))

    calibrated = sorted({b.content_type for b in written})
    reason = ""
    if not calibrated:
        # Never return a silent empty result — say which of the two thresholds was missed.
        if too_short and not per_type:
            reason = (
                f"None of your {too_short} indexed piece(s) reach {MIN_BASELINE_WORDS} words, which "
                "is the minimum for a stable statistical sample. They are still used for voice "
                "retrieval — baselines just need longer pieces. Add some fuller articles or posts."
            )
        elif skipped:
            reason = (
                f"No content type has {MIN_SAMPLES} pieces of at least {MIN_BASELINE_WORDS} words yet: "
                + "; ".join(f"{k} has {v}" for k, v in skipped.items())
            )
        else:
            reason = "Nothing indexed yet — register a directory of your writing first."

    return {
        "calibrated_types": calibrated,
        "metrics_written": len(written),
        "oracle_calibrated": sorted({b.content_type for b in written if b.metric.startswith("oracle_")}),
        "oracle_note": oracle_failed or "",
        "too_short_for_baselines": too_short,
        "reason": reason,
        "skipped_types": {
            k: f"{v} usable piece(s), need {MIN_SAMPLES}" for k, v in skipped.items()
        },
    }


def load_baseline_overrides(
    content_type: str, project: int | str | None = None
) -> dict[str, tuple[float, float, int]]:
    project_id = projects.resolve(project)
    with connect() as conn:
        rows = conn.execute(
            """SELECT metric, human_mean, human_std, n FROM baselines
               WHERE project_id=? AND content_type=?""",
            (project_id, content_type),
        ).fetchall()
    return {r["metric"]: (r["human_mean"], r["human_std"], r["n"]) for r in rows}


# --- overview ---------------------------------------------------------------

def kb_stats(project: int | str | None = None) -> dict:
    project_id = projects.resolve(project)
    with connect() as conn:
        exemplars = conn.execute(
            """SELECT content_type,
                      COUNT(DISTINCT COALESCE('f' || file_id, source_hash)) sources,
                      COUNT(*) chunks
               FROM kb_exemplars WHERE project_id=? GROUP BY content_type""",
            (project_id,),
        ).fetchall()
        facts = conn.execute(
            "SELECT COUNT(*) c FROM kb_facts WHERE project_id=?", (project_id,)
        ).fetchone()["c"]
        style = conn.execute(
            "SELECT kind, COUNT(*) c FROM kb_style WHERE project_id=? GROUP BY kind", (project_id,)
        ).fetchall()
        calibrated = conn.execute(
            """SELECT content_type, MAX(n) n FROM baselines
               WHERE project_id=? GROUP BY content_type""",
            (project_id,),
        ).fetchall()

    by_type = {
        r["content_type"]: {"sources": r["sources"], "chunks": r["chunks"]} for r in exemplars
    }
    project = projects.get(project_id) or {}
    return {
        "project_id": project_id,
        "project_name": project.get("name", ""),
        "exemplars_by_type": by_type,
        "exemplar_sources_total": sum(v["sources"] for v in by_type.values()),
        "facts": facts,
        "style_rules": {r["kind"]: r["c"] for r in style},
        "calibrated_baselines": {r["content_type"]: r["n"] for r in calibrated},
        "embedding_backend": embed.backend_note(),
        "readiness": _readiness(by_type, facts),
    }


def _plural(n: int, singular: str, plural: str | None = None) -> str:
    return f"{n} {singular if n == 1 else (plural or singular + 's')}"


def _readiness(by_type: dict, facts: int) -> str:
    """Spec §12.5: rewrites are only as good as the KB. Say so plainly."""
    sources = sum(v["sources"] for v in by_type.values())
    if sources == 0:
        return (
            "EMPTY — rewrites will have no voice exemplars and no facts to inject, so they "
            "will read generic and may flag anyway. Add exemplars before relying on rewrite output."
        )
    if sources < MIN_SAMPLES:
        return (
            f"THIN — only {_plural(sources, 'piece')} of your writing indexed. Baselines still use "
            f"shipped defaults and voice matching is weak. {MIN_SAMPLES} pieces of one content type "
            "unlocks measured baselines; 20 is the target."
        )
    if facts == 0:
        return (
            f"VOICE ONLY — {_plural(sources, 'piece')} of your writing indexed, but no facts. "
            "Rewrites can match your voice but cannot replace generic claims with real specifics, "
            "which is the main lever on detection."
        )
    return f"READY — {_plural(sources, 'piece')} of your writing indexed, {_plural(facts, 'fact')}."
