"""Directory-backed knowledge base sources.

You register a path; the files stay where they are. Nothing is copied out of your
directories and nothing in them is ever written, renamed, or deleted — the indexer
opens files read-only and the only state it keeps is in `~/.humanizer`.

A re-scan reconciles the index against the directory: files whose mtime and size
are unchanged are skipped entirely, changed files are re-chunked, and files that
have disappeared have their chunks dropped. That is what keeps a 489-file
directory fast to re-open after the first index.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from humanizer.db import connect, now, to_blob
from humanizer.kb import embed
from humanizer.kb.store import chunk

TEXT_EXTENSIONS = {".md", ".markdown", ".txt", ".rst", ".mdx"}
DOCX_EXTENSIONS = {".docx"}
SUPPORTED = TEXT_EXTENSIONS | DOCX_EXTENSIONS

# Directories that never contain writing worth learning voice from.
SKIP_DIRS = {
    ".git", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".tox",
    "dist", "build", ".next", ".cache", "site-packages", ".obsidian", ".trash",
}

MIN_WORDS = 60          # below this a file is too short to teach voice
MAX_BYTES = 2_000_000   # skip anything implausibly large for prose


@dataclass
class ScanResult:
    source_id: int
    path: str
    content_type: str
    indexed: int = 0
    updated: int = 0
    unchanged: int = 0
    skipped: int = 0
    removed: int = 0
    errors: int = 0
    chunks: int = 0
    words: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "path": self.path,
            "content_type": self.content_type,
            "indexed": self.indexed,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "skipped": self.skipped,
            "removed": self.removed,
            "errors": self.errors,
            "chunks": self.chunks,
            "words": self.words,
            "notes": self.notes[:20],
        }


def register(project_id: int, path: str, content_type: str = "generic", recursive: bool = True) -> dict:
    """Register a directory. Validates it exists and is readable; does not scan."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"no such directory: {resolved}")
    if not resolved.is_dir():
        raise NotADirectoryError(f"not a directory: {resolved}")
    if not os.access(resolved, os.R_OK | os.X_OK):
        raise PermissionError(f"cannot read directory: {resolved}")

    with connect() as conn:
        existing = conn.execute(
            "SELECT id FROM kb_sources WHERE project_id=? AND path=?",
            (project_id, str(resolved)),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE kb_sources SET content_type=?, recursive=? WHERE id=?",
                (content_type, int(recursive), existing["id"]),
            )
            return {"id": existing["id"], "path": str(resolved), "content_type": content_type,
                    "already_registered": True}
        cur = conn.execute(
            """INSERT INTO kb_sources (project_id, path, content_type, recursive, created_at)
               VALUES (?,?,?,?,?)""",
            (project_id, str(resolved), content_type, int(recursive), now()),
        )
        return {"id": cur.lastrowid, "path": str(resolved), "content_type": content_type,
                "already_registered": False}


def unregister(source_id: int) -> dict:
    """Drop a source and its indexed chunks. Files on disk are untouched."""
    with connect() as conn:
        conn.execute(
            "DELETE FROM kb_exemplars WHERE file_id IN (SELECT id FROM kb_files WHERE source_id=?)",
            (source_id,),
        )
        conn.execute("DELETE FROM kb_files WHERE source_id=?", (source_id,))
        conn.execute("DELETE FROM kb_sources WHERE id=?", (source_id,))
    return {"unregistered": source_id}


def sources_for(project_id: int) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT s.*,
                      (SELECT COUNT(*) FROM kb_files f WHERE f.source_id=s.id AND f.status='indexed') files,
                      (SELECT COALESCE(SUM(f.chunk_count),0) FROM kb_files f WHERE f.source_id=s.id) chunks,
                      (SELECT COALESCE(SUM(f.word_count),0) FROM kb_files f WHERE f.source_id=s.id) words,
                      (SELECT COUNT(*) FROM kb_files f WHERE f.source_id=s.id AND f.status!='indexed') problems
               FROM kb_sources s WHERE s.project_id=? ORDER BY s.path""",
            (project_id,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["exists"] = Path(r["path"]).is_dir()
        out.append(d)
    return out


def _read(path: Path) -> str:
    if path.suffix.lower() in DOCX_EXTENSIONS:
        import docx  # imported lazily; only needed if .docx files are present

        return "\n\n".join(p.text for p in docx.Document(str(path)).paragraphs if p.text.strip())
    return path.read_text(encoding="utf-8", errors="replace")


def walk(root: Path, recursive: bool = True) -> list[Path]:
    """Collect candidate files, pruning noise directories as we descend."""
    found: list[Path] = []
    if not recursive:
        return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            if Path(name).suffix.lower() in SUPPORTED and not name.startswith("."):
                found.append(Path(dirpath) / name)
    return sorted(found)


def scan(source_id: int, *, force: bool = False, progress=None) -> ScanResult:
    """Reconcile one source's index against what is actually on disk."""
    with connect() as conn:
        source = conn.execute("SELECT * FROM kb_sources WHERE id=?", (source_id,)).fetchone()
        if not source:
            raise ValueError(f"no such source: {source_id}")
        known = {
            r["path"]: r
            for r in conn.execute("SELECT * FROM kb_files WHERE source_id=?", (source_id,))
        }

    root = Path(source["path"])
    result = ScanResult(source_id=source_id, path=str(root), content_type=source["content_type"])
    if not root.is_dir():
        result.notes.append(f"directory is missing or unreadable: {root}")
        return result

    files = walk(root, bool(source["recursive"]))
    seen: set[str] = set()

    for i, path in enumerate(files):
        key = str(path)
        seen.add(key)
        if progress and i % 25 == 0:
            progress(i, len(files), key)
        try:
            stat = path.stat()
        except OSError as e:
            result.errors += 1
            result.notes.append(f"{path.name}: {e}")
            continue

        if stat.st_size > MAX_BYTES:
            _mark(source_id, key, stat, 0, 0, "skipped", "file too large for prose")
            result.skipped += 1
            continue

        prior = known.get(key)
        if prior and not force and prior["mtime"] == stat.st_mtime and prior["size"] == stat.st_size:
            result.unchanged += 1
            if prior["status"] == "indexed":
                result.chunks += prior["chunk_count"]
                result.words += prior["word_count"]
            continue

        try:
            text = _read(path)
        except Exception as e:  # unreadable, wrong encoding, corrupt docx
            _mark(source_id, key, stat, 0, 0, "error", str(e)[:200])
            result.errors += 1
            result.notes.append(f"{path.name}: {e}")
            continue

        word_count = len(text.split())
        if word_count < MIN_WORDS:
            _mark(source_id, key, stat, word_count, 0, "skipped", f"only {word_count} words")
            result.skipped += 1
            continue

        pieces = chunk(text)
        if not pieces:
            _mark(source_id, key, stat, word_count, 0, "skipped", "no chunkable content")
            result.skipped += 1
            continue

        vectors = embed.encode(pieces)
        file_id = _mark(source_id, key, stat, word_count, len(pieces), "indexed", None)

        with connect() as conn:
            conn.execute("DELETE FROM kb_exemplars WHERE file_id=?", (file_id,))
            conn.executemany(
                """INSERT INTO kb_exemplars
                   (project_id, file_id, content_type, title, author, chunk_index, chunk_text,
                    embedding, quality_flag, source_hash, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                [
                    (
                        source["project_id"], file_id, source["content_type"], path.name, None,
                        idx, piece, to_blob(vectors[idx]), "good", key, now(),
                    )
                    for idx, piece in enumerate(pieces)
                ],
            )

        result.chunks += len(pieces)
        result.words += word_count
        if prior:
            result.updated += 1
        else:
            result.indexed += 1

    # Files that vanished from disk lose their chunks.
    gone = set(known) - seen
    if gone:
        with connect() as conn:
            for key in gone:
                file_id = known[key]["id"]
                conn.execute("DELETE FROM kb_exemplars WHERE file_id=?", (file_id,))
                conn.execute("DELETE FROM kb_files WHERE id=?", (file_id,))
        result.removed = len(gone)

    with connect() as conn:
        conn.execute("UPDATE kb_sources SET last_scanned_at=? WHERE id=?", (now(), source_id))
    return result


def _mark(source_id: int, path: str, stat, words: int, chunks: int, status: str, note: str | None) -> int:
    with connect() as conn:
        conn.execute(
            """INSERT INTO kb_files
               (source_id, path, mtime, size, word_count, chunk_count, status, note, indexed_at)
               VALUES (?,?,?,?,?,?,?,?,?)
               ON CONFLICT(source_id, path) DO UPDATE SET
                 mtime=excluded.mtime, size=excluded.size, word_count=excluded.word_count,
                 chunk_count=excluded.chunk_count, status=excluded.status,
                 note=excluded.note, indexed_at=excluded.indexed_at""",
            (source_id, path, stat.st_mtime, stat.st_size, words, chunks, status, note, now()),
        )
        return conn.execute(
            "SELECT id FROM kb_files WHERE source_id=? AND path=?", (source_id, path)
        ).fetchone()["id"]


def scan_project(project_id: int, *, force: bool = False, progress=None) -> list[dict]:
    return [scan(s["id"], force=force, progress=progress).to_dict() for s in sources_for(project_id)]


def preview(path: str, recursive: bool = True) -> dict:
    """What a directory would contribute, without indexing it. Used by the UI before you commit."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    files = walk(root, recursive)
    by_ext: dict[str, int] = {}
    for f in files:
        by_ext[f.suffix.lower()] = by_ext.get(f.suffix.lower(), 0) + 1
    return {
        "path": str(root),
        "file_count": len(files),
        "by_extension": by_ext,
        "sample": [str(f.relative_to(root)) for f in files[:12]],
    }


def problem_files(source_id: int, limit: int = 100) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT path, status, note, word_count FROM kb_files
               WHERE source_id=? AND status!='indexed' ORDER BY path LIMIT ?""",
            (source_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]
