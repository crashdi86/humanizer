"""Projects: named, isolated knowledge bases.

Each project owns its exemplars, facts, style rules, and measured baselines, so
Project A's voice never leaks into Project B's rewrites. One project is "active"
at a time; the MCP tools read that, which is what lets "humanize this" in any
Claude Code session resolve to the right knowledge base without naming it.
"""

from __future__ import annotations

from humanizer.db import connect, get_state, now, set_state

ACTIVE_KEY = "active_project_id"
DEFAULT_NAME = "default"


def create(name: str, description: str = "") -> dict:
    name = name.strip()
    if not name:
        raise ValueError("project name is required")
    with connect() as conn:
        existing = conn.execute("SELECT id FROM projects WHERE name=?", (name,)).fetchone()
        if existing:
            raise ValueError(f"a project named {name!r} already exists")
        cur = conn.execute(
            "INSERT INTO projects (name, description, created_at) VALUES (?,?,?)",
            (name, description, now()),
        )
        project_id = cur.lastrowid
    if not get_state(ACTIVE_KEY):
        set_active(project_id)
    return {"id": project_id, "name": name, "description": description}


def ensure_default() -> int:
    """Guarantee at least one project exists, so nothing has to handle the empty case."""
    with connect() as conn:
        row = conn.execute("SELECT id FROM projects ORDER BY id LIMIT 1").fetchone()
        if row:
            return row["id"]
    return create(DEFAULT_NAME, "Created automatically")["id"]


def active_id() -> int:
    """The current project, creating a default one if the database is brand new."""
    raw = get_state(ACTIVE_KEY)
    if raw:
        with connect() as conn:
            row = conn.execute("SELECT id FROM projects WHERE id=?", (int(raw),)).fetchone()
        if row:
            return int(raw)
    project_id = ensure_default()
    set_active(project_id)
    return project_id


def set_active(project_id: int) -> None:
    set_state(ACTIVE_KEY, str(int(project_id)))


def resolve(project: int | str | None) -> int:
    """Accept an id, a name, or nothing (meaning: the active project)."""
    if project is None or project == "":
        return active_id()
    if isinstance(project, int) or str(project).isdigit():
        return int(project)
    with connect() as conn:
        row = conn.execute("SELECT id FROM projects WHERE name=?", (str(project),)).fetchone()
    if not row:
        raise ValueError(f"no project named {project!r}")
    return row["id"]


def get(project_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    return dict(row) if row else None


def listing() -> list[dict]:
    active = active_id()
    with connect() as conn:
        rows = conn.execute(
            """SELECT p.id, p.name, p.description, p.created_at,
                      (SELECT COUNT(*) FROM kb_sources s WHERE s.project_id=p.id) sources,
                      (SELECT COUNT(*) FROM kb_exemplars e WHERE e.project_id=p.id) chunks,
                      (SELECT COUNT(*) FROM kb_facts f WHERE f.project_id=p.id) facts
               FROM projects p ORDER BY p.name"""
        ).fetchall()
    return [dict(r) | {"active": r["id"] == active} for r in rows]


def delete(project_id: int) -> dict:
    """Remove a project and everything indexed under it. Files on disk are untouched."""
    with connect() as conn:
        for table in ("kb_exemplars", "kb_facts", "kb_style", "baselines"):
            conn.execute(f"DELETE FROM {table} WHERE project_id=?", (project_id,))
        conn.execute("DELETE FROM kb_sources WHERE project_id=?", (project_id,))
        conn.execute("DELETE FROM projects WHERE id=?", (project_id,))
    remaining = listing()
    if remaining and not any(p["active"] for p in remaining):
        set_active(remaining[0]["id"])
    return {"deleted": project_id, "remaining": len(remaining)}


def rename(project_id: int, name: str, description: str | None = None) -> dict:
    with connect() as conn:
        conn.execute(
            "UPDATE projects SET name=?, description=COALESCE(?, description) WHERE id=?",
            (name.strip(), description, project_id),
        )
    return get(project_id) or {}
