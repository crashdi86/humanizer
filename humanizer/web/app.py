"""HTTP API and static host for the local UI.

Built on Starlette, which is already a dependency of the MCP SDK, so the UI adds
no new packages. The server binds to 127.0.0.1 and holds no auth because it is a
single-user local tool — but that also means it must never be bound to 0.0.0.0.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from humanizer import ENGINE_VERSION, agent, detectors, io
from humanizer.analysis import engine
from humanizer.config import CONTENT_TYPES, REPORT_DIR, ensure_dirs
from humanizer.db import connect
from humanizer.kb import embed, projects, sources, store
from humanizer.report import html as report_html
from humanizer.rewrite import brief as brief_mod
from humanizer.rewrite import gates as gates_mod
from humanizer.web import jobs

STATIC_DIR = Path(__file__).parent / "static"


async def _body(request: Request) -> dict:
    try:
        return await request.json()
    except (json.JSONDecodeError, ValueError):
        return {}


def ok(data: Any) -> JSONResponse:
    return JSONResponse(data)


def fail(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _analysis_payload(analysis, report_path: Path | None = None) -> dict:
    return {
        "risk": analysis.risk,
        "risk_band": engine.risk_band(analysis.risk),
        "word_count": analysis.metrics.word_count,
        "sentence_count": analysis.metrics.sentence_count,
        "content_type": analysis.content_type,
        "counts_by_severity": analysis.severity_counts(),
        "baseline_calibrated": analysis.baselines.is_calibrated,
        "oracle": analysis.oracle.to_dict() | {"sentences": len(analysis.oracle.sentences)},
        "findings": [
            {
                "severity": f.severity,
                "category": f.category,
                "layer": f.layer,
                "title": f.title,
                "explanation": f.explanation,
                "fix": f.fix,
                "occurrences": len(f.evidence),
                "examples": [e.text[:120] for e in f.evidence[:6]],
            }
            for f in analysis.findings
        ],
        "report": report_path.name if report_path else None,
    }


# --- state ------------------------------------------------------------------

async def get_state(request: Request) -> JSONResponse:
    project_id = projects.active_id()
    return ok(
        {
            "projects": projects.listing(),
            "active_project": project_id,
            "sources": sources.sources_for(project_id),
            "kb": store.kb_stats(project_id),
            "content_types": list(CONTENT_TYPES),
            "agent": agent.available(),
            "detectors": detectors.status(),
            "embedding_backend": embed.backend_note(),
            "engine_version": ENGINE_VERSION,
            "supported_extensions": sorted(sources.SUPPORTED),
        }
    )


# --- projects ---------------------------------------------------------------

async def create_project(request: Request) -> JSONResponse:
    data = await _body(request)
    try:
        project = projects.create(data.get("name", ""), data.get("description", ""))
    except ValueError as e:
        return fail(str(e))
    return ok(project)


async def activate_project(request: Request) -> JSONResponse:
    projects.set_active(int(request.path_params["project_id"]))
    return ok({"active_project": projects.active_id()})


async def delete_project(request: Request) -> JSONResponse:
    return ok(projects.delete(int(request.path_params["project_id"])))


# --- sources ----------------------------------------------------------------

async def preview_source(request: Request) -> JSONResponse:
    data = await _body(request)
    try:
        return ok(sources.preview(data.get("path", ""), bool(data.get("recursive", True))))
    except (OSError, ValueError) as e:
        return fail(str(e))


async def add_source(request: Request) -> JSONResponse:
    data = await _body(request)
    project_id = projects.active_id()
    try:
        source = sources.register(
            project_id,
            data.get("path", ""),
            data.get("content_type", "generic"),
            bool(data.get("recursive", True)),
        )
    except (OSError, ValueError) as e:
        return fail(str(e))

    source_id = source["id"]

    def work(job: jobs.Job) -> dict:
        def report(current: int, total: int, path: str) -> None:
            jobs.progress(job, current, total, f"indexing {Path(path).name}")

        return sources.scan(source_id, progress=report).to_dict()

    return ok({"source": source, "job": jobs.submit("scan", work).to_dict()})


async def scan_source(request: Request) -> JSONResponse:
    source_id = int(request.path_params["source_id"])
    force = request.query_params.get("force") == "1"

    def work(job: jobs.Job) -> dict:
        def report(current: int, total: int, path: str) -> None:
            jobs.progress(job, current, total, f"indexing {Path(path).name}")

        return sources.scan(source_id, force=force, progress=report).to_dict()

    return ok(jobs.submit("scan", work).to_dict())


async def scan_all(request: Request) -> JSONResponse:
    project_id = projects.active_id()
    force = request.query_params.get("force") == "1"

    def work(job: jobs.Job) -> dict:
        def report(current: int, total: int, path: str) -> None:
            jobs.progress(job, current, total, f"indexing {Path(path).name}")

        return {"scans": sources.scan_project(project_id, force=force, progress=report)}

    return ok(jobs.submit("scan", work).to_dict())


async def delete_source(request: Request) -> JSONResponse:
    return ok(sources.unregister(int(request.path_params["source_id"])))


async def source_problems(request: Request) -> JSONResponse:
    return ok({"files": sources.problem_files(int(request.path_params["source_id"]))})


# --- knowledge base ---------------------------------------------------------

async def list_facts(request: Request) -> JSONResponse:
    return ok({"facts": store.all_facts()})


async def add_fact(request: Request) -> JSONResponse:
    data = await _body(request)
    if not data.get("statement") or not data.get("source"):
        return fail("a fact needs both a statement and a source")
    return ok(
        store.add_fact(
            data["statement"], data["source"], data.get("as_of_date") or None, data.get("tags", "")
        )
    )


async def delete_fact(request: Request) -> JSONResponse:
    return ok(store.delete_fact(int(request.path_params["fact_id"])))


async def list_style(request: Request) -> JSONResponse:
    return ok({"style": store.get_style()})


async def add_style(request: Request) -> JSONResponse:
    data = await _body(request)
    try:
        return ok(
            store.set_style(
                data.get("kind", ""), data.get("key", ""), data.get("value", ""),
                data.get("content_type") or None, data.get("note", ""),
            )
        )
    except ValueError as e:
        return fail(str(e))


async def delete_style(request: Request) -> JSONResponse:
    return ok(store.delete_style(int(request.path_params["style_id"])))


async def calibrate(request: Request) -> JSONResponse:
    project_id = projects.active_id()

    def work(job: jobs.Job) -> dict:
        job.message = "measuring your exemplars"
        return store.recompute_baselines(project=project_id)

    return ok(jobs.submit("calibrate", work).to_dict())


# --- analysis and rewriting -------------------------------------------------

def _load_input(data: dict) -> tuple[str, str]:
    text, file_path = data.get("text", "").strip(), data.get("file_path", "").strip()
    if not text and not file_path:
        raise ValueError("paste some text or give a file path")
    return io.load(text or None, file_path or None)


async def analyze(request: Request) -> JSONResponse:
    data = await _body(request)
    try:
        text, source = _load_input(data)
    except (OSError, ValueError, RuntimeError) as e:
        return fail(str(e))
    content_type = data.get("content_type", "generic")
    project_id = projects.active_id()

    def work(job: jobs.Job) -> dict:
        job.message = "running rules, statistics, and the local oracle"
        analysis = engine.analyze(
            text,
            content_type,
            baseline_overrides=store.load_baseline_overrides(content_type, project_id),
            use_oracle=bool(data.get("use_oracle", True)),
        )
        path = report_html.write(analysis, name=source, title=f"Analysis — {source}")
        return _analysis_payload(analysis, path) | {"source": source, "text": text}

    return ok(jobs.submit("analyze", work).to_dict())


async def build_brief(request: Request) -> JSONResponse:
    data = await _body(request)
    try:
        text, source = _load_input(data)
    except (OSError, ValueError, RuntimeError) as e:
        return fail(str(e))
    content_type = data.get("content_type", "generic")
    strength = data.get("strength", "standard")
    keywords = [k.strip() for k in data.get("seo_keywords", "").split(",") if k.strip()] or None
    project_id = projects.active_id()

    def work(job: jobs.Job) -> dict:
        job.message = "analyzing and retrieving from the knowledge base"
        analysis = engine.analyze(
            text,
            content_type,
            baseline_overrides=store.load_baseline_overrides(content_type, project_id),
        )
        brief = brief_mod.build(
            analysis, strength=strength, seo_keywords=keywords, project=project_id
        )
        path = report_html.write(analysis, name=source, title=f"Pre-rewrite — {source}")
        return {
            "analysis": _analysis_payload(analysis, path),
            "brief": brief.instructions,
            "banned_words": brief.banned_words,
            "kb_warning": brief.kb_warning,
            "sections": len(brief.sections),
            "source": source,
            "text": text,
        }

    return ok(jobs.submit("brief", work).to_dict())


async def run_rewrite(request: Request) -> JSONResponse:
    data = await _body(request)
    brief_text = data.get("brief", "").strip()
    if not brief_text:
        return fail("no brief to run")
    timeout = int(data.get("timeout", agent.DEFAULT_TIMEOUT))

    def work(job: jobs.Job) -> dict:
        job.message = "Claude is rewriting — typically 1–3 minutes for a full document"
        result = agent.rewrite(brief_text, timeout=timeout)
        if not result.ok:
            raise RuntimeError(result.error)
        return {"rewrite": result.text, "seconds": round(result.seconds, 1)}

    return ok(jobs.submit("rewrite", work).to_dict())


async def verify(request: Request) -> JSONResponse:
    data = await _body(request)
    original, rewritten = data.get("original", ""), data.get("rewrite", "")
    if not original or not rewritten:
        return fail("verification needs both the original and the rewrite")
    content_type = data.get("content_type", "generic")
    strength = data.get("strength", "standard")
    project_id = projects.active_id()

    def work(job: jobs.Job) -> dict:
        job.message = "re-scoring and running quality gates"
        overrides = store.load_baseline_overrides(content_type, project_id)
        before = engine.analyze(original, content_type, baseline_overrides=overrides)
        after = engine.analyze(rewritten, content_type, baseline_overrides=overrides)
        gates, summary = gates_mod.check(original, rewritten, content_type, strength, project_id)
        path = report_html.write(
            before,
            name="verify",
            title="Rewrite verification",
            rewrite=rewritten,
            rewrite_analysis=after,
            gates=gates,
        )
        return {
            "passed": summary["passed"],
            "risk_before": before.risk,
            "risk_after": after.risk,
            "oracle_before": round(before.oracle.mean_nll, 2) if before.oracle.available else None,
            "oracle_after": round(after.oracle.mean_nll, 2) if after.oracle.available else None,
            "gates": [g.to_dict() for g in gates],
            "critical_failures": summary["critical_failures"],
            "warnings": summary["warnings"],
            "still_flagged": [
                {"severity": f.severity, "title": f.title, "fix": f.fix}
                for f in after.findings
                if f.severity in ("critical", "high")
            ][:10],
            "report": path.name,
        }

    return ok(jobs.submit("verify", work).to_dict())


# --- jobs, history, reports -------------------------------------------------

async def job_status(request: Request) -> JSONResponse:
    job = jobs.get(request.path_params["job_id"])
    if not job:
        return fail("no such job — it may have been pruned", 404)
    return ok(job.to_dict())


async def history(request: Request) -> JSONResponse:
    ensure_dirs()
    files = sorted(REPORT_DIR.glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
    with connect() as conn:
        docs = conn.execute(
            """SELECT d.id, d.title, d.content_type, d.created_at, a.risk
               FROM documents d LEFT JOIN analyses a ON a.document_id = d.id
               ORDER BY d.id DESC LIMIT 40"""
        ).fetchall()
    return ok(
        {
            "reports": [
                {"name": f.name, "modified": int(f.stat().st_mtime), "size": f.stat().st_size}
                for f in files
            ],
            "documents": [dict(r) for r in docs],
        }
    )


async def serve_report(request: Request) -> Response:
    name = request.path_params["name"]
    path = (REPORT_DIR / name).resolve()
    # Contain path traversal: the resolved file must still live in the reports directory.
    if not str(path).startswith(str(REPORT_DIR.resolve())) or not path.is_file():
        raise HTTPException(404, "no such report")
    return FileResponse(path, media_type="text/html")


async def index(request: Request) -> Response:
    # No caching: the UI is a single local file, and a stale copy after an edit or an
    # upgrade is far more costly here than re-sending 40 KB over loopback.
    return FileResponse(
        STATIC_DIR / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-store, must-revalidate"},
    )


routes = [
    Route("/", index),
    Route("/api/state", get_state),
    Route("/api/projects", create_project, methods=["POST"]),
    Route("/api/projects/{project_id:int}/activate", activate_project, methods=["POST"]),
    Route("/api/projects/{project_id:int}", delete_project, methods=["DELETE"]),
    Route("/api/sources/preview", preview_source, methods=["POST"]),
    Route("/api/sources", add_source, methods=["POST"]),
    Route("/api/sources/scan-all", scan_all, methods=["POST"]),
    Route("/api/sources/{source_id:int}/scan", scan_source, methods=["POST"]),
    Route("/api/sources/{source_id:int}/problems", source_problems),
    Route("/api/sources/{source_id:int}", delete_source, methods=["DELETE"]),
    Route("/api/facts", list_facts),
    Route("/api/facts", add_fact, methods=["POST"]),
    Route("/api/facts/{fact_id:int}", delete_fact, methods=["DELETE"]),
    Route("/api/style", list_style),
    Route("/api/style", add_style, methods=["POST"]),
    Route("/api/style/{style_id:int}", delete_style, methods=["DELETE"]),
    Route("/api/calibrate", calibrate, methods=["POST"]),
    Route("/api/analyze", analyze, methods=["POST"]),
    Route("/api/brief", build_brief, methods=["POST"]),
    Route("/api/rewrite", run_rewrite, methods=["POST"]),
    Route("/api/verify", verify, methods=["POST"]),
    Route("/api/jobs/{job_id}", job_status),
    Route("/api/history", history),
    Route("/report/{name}", serve_report),
    Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
]

app = Starlette(routes=routes)


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import threading
    import webbrowser

    import uvicorn

    ensure_dirs()
    projects.ensure_default()
    url = f"http://{host}:{port}"
    print(f"\n  Humanizer UI → {url}\n  (local only; press Ctrl-C to stop)\n")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
