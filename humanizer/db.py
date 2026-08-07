"""SQLite storage. One file under ~/.humanizer, no server, no network.

The schema mirrors the spec's §9 data model, minus the multi-tenant columns —
but table and column names are kept identical so the same queries port to
Postgres unchanged if this is ever productized.

Embeddings are stored as raw float32 BLOBs and searched by brute-force cosine in
numpy. At KB sizes below ~50k chunks that is faster than an index and avoids
depending on sqlite extension loading. Swap in sqlite-vec if that ever changes.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import numpy as np

from humanizer.config import DB_PATH, ensure_dirs

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

-- A project scopes a knowledge base: its own exemplars, facts, style, and baselines.
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at TEXT NOT NULL
);

-- A registered directory on disk. Files are read in place and never copied or modified;
-- the directory stays the source of truth and re-scans reconcile the index against it.
CREATE TABLE IF NOT EXISTS kb_sources (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    content_type TEXT NOT NULL DEFAULT 'generic',
    recursive INTEGER NOT NULL DEFAULT 1,
    last_scanned_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, path)
);

-- One row per indexed file, keyed on mtime+size so a re-scan only touches what changed.
CREATE TABLE IF NOT EXISTS kb_files (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES kb_sources(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    word_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'indexed',   -- indexed | skipped | error
    note TEXT,
    indexed_at TEXT NOT NULL,
    UNIQUE(source_id, path)
);
CREATE INDEX IF NOT EXISTS idx_kb_files_source ON kb_files(source_id);

CREATE TABLE IF NOT EXISTS app_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    title TEXT,
    content_type TEXT NOT NULL DEFAULT 'generic',
    original_text TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'analyzed',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(text_hash);

CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    engine_version TEXT NOT NULL,
    risk INTEGER NOT NULL,
    overall_scores TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY,
    analysis_id INTEGER REFERENCES analyses(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    explanation TEXT NOT NULL,
    fix TEXT NOT NULL,
    metric REAL,
    baseline REAL,
    layer TEXT,
    evidence TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rewrites (
    id INTEGER PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    analysis_id INTEGER,
    settings TEXT NOT NULL,
    output_text TEXT NOT NULL,
    quality_report TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kb_exemplars (
    id INTEGER PRIMARY KEY,
    content_type TEXT NOT NULL,
    title TEXT,
    author TEXT,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    chunk_text TEXT NOT NULL,
    embedding BLOB,
    quality_flag TEXT NOT NULL DEFAULT 'good',
    source_hash TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exemplars_type ON kb_exemplars(content_type);
CREATE INDEX IF NOT EXISTS idx_exemplars_source ON kb_exemplars(source_hash);

CREATE TABLE IF NOT EXISTS kb_style (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,           -- terminology | banned | tone | pillar | channel_rule
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    content_type TEXT,            -- null = applies everywhere
    note TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(kind, key, content_type)
);

CREATE TABLE IF NOT EXISTS kb_facts (
    id INTEGER PRIMARY KEY,
    statement TEXT NOT NULL,
    source TEXT NOT NULL,
    as_of_date TEXT,
    tags TEXT NOT NULL DEFAULT '',
    embedding BLOB,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS baselines (
    content_type TEXT NOT NULL,
    metric TEXT NOT NULL,
    human_mean REAL NOT NULL,
    human_std REAL NOT NULL,
    n INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (content_type, metric)
);

CREATE TABLE IF NOT EXISTS detector_runs (
    id INTEGER PRIMARY KEY,
    text_hash TEXT NOT NULL,
    detector TEXT NOT NULL,
    score REAL,
    raw_response TEXT,
    cost_cents REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(text_hash, detector)
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Columns added after v0.1 shipped. Applied idempotently on every connect, which is
# cheap and means no separate migration step to forget.
_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("kb_exemplars", "project_id", "INTEGER"),
    ("kb_exemplars", "file_id", "INTEGER"),
    ("kb_facts", "project_id", "INTEGER"),
    ("kb_style", "project_id", "INTEGER"),
    ("baselines", "project_id", "INTEGER"),
    ("documents", "project_id", "INTEGER"),
    ("rewrites", "project_id", "INTEGER"),
)


def _migrate(conn: sqlite3.Connection) -> None:
    for table, column, decl in _ADDED_COLUMNS:
        cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    # `baselines` was keyed on (content_type, metric); with projects it must also key on
    # project. SQLite can't alter a primary key, so the table is rebuilt once.
    pk = [r["name"] for r in conn.execute("PRAGMA table_info(baselines)") if r["pk"]]
    if "project_id" not in pk:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS baselines_v2 (
                project_id INTEGER NOT NULL DEFAULT 0,
                content_type TEXT NOT NULL,
                metric TEXT NOT NULL,
                human_mean REAL NOT NULL,
                human_std REAL NOT NULL,
                n INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (project_id, content_type, metric)
            );
            INSERT OR IGNORE INTO baselines_v2
                (project_id, content_type, metric, human_mean, human_std, n, updated_at)
                SELECT COALESCE(project_id, 0), content_type, metric, human_mean,
                       human_std, n, updated_at FROM baselines;
            DROP TABLE baselines;
            ALTER TABLE baselines_v2 RENAME TO baselines;
            """
        )

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_exemplars_project ON kb_exemplars(project_id)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_project ON kb_facts(project_id)")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        _migrate(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


# --- active project ---------------------------------------------------------

def get_state(key: str, default: str = "") -> str:
    with connect() as conn:
        row = conn.execute("SELECT value FROM app_state WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def set_state(key: str, value: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO app_state (key, value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )


def to_blob(vec: np.ndarray | None) -> bytes | None:
    if vec is None:
        return None
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def cosine_search(
    query: np.ndarray, rows: list[sqlite3.Row], k: int, blob_field: str = "embedding"
) -> list[tuple[sqlite3.Row, float]]:
    """Brute-force cosine over stored embeddings."""
    vectors, keep = [], []
    for r in rows:
        v = from_blob(r[blob_field])
        if v is None or v.size == 0:
            continue
        vectors.append(v)
        keep.append(r)
    if not vectors:
        return []
    dim = min(len(v) for v in vectors)
    matrix = np.vstack([v[:dim] for v in vectors])
    q = np.asarray(query, dtype=np.float32)[:dim]

    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)
    q_norm = q / (np.linalg.norm(q) + 1e-9)
    scores = matrix_norm @ q_norm

    order = np.argsort(-scores)[:k]
    return [(keep[i], float(scores[i])) for i in order]


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def loads(s: str | None, default: Any = None) -> Any:
    if not s:
        return default
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return default
