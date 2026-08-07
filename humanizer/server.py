"""The MCP server.

Every tool here is deterministic local computation. None of them call a language
model — the `humanize` tool returns an instruction brief that the calling agent
executes with its own model, which is what makes this free to run under a Claude
Code subscription instead of per-token API billing.
"""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Any

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from humanizer import ENGINE_VERSION, detectors, io
from humanizer.analysis import engine
from humanizer.analysis.engine import Analysis
from humanizer.config import CONTENT_TYPES, DATA_DIR
from humanizer.db import connect, dumps, now
from humanizer.kb import embed, projects, sources, store
from humanizer.report import html as report_html
from humanizer.rewrite import brief as brief_mod
from humanizer.rewrite import gates as gates_mod

mcp = _Server("humanizer")


# --- persistence ------------------------------------------------------------

def _save_analysis(analysis: Analysis, title: str | None) -> tuple[int, int]:
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO documents (title, content_type, original_text, text_hash, status, created_at)
               VALUES (?,?,?,?,?,?)""",
            (title, analysis.content_type, analysis.text, analysis.text_hash, "analyzed", now()),
        )
        doc_id = cur.lastrowid
        cur = conn.execute(
            """INSERT INTO analyses (document_id, engine_version, risk, overall_scores, created_at)
               VALUES (?,?,?,?,?)""",
            (doc_id, ENGINE_VERSION, analysis.risk, dumps(analysis.metrics.to_dict()), now()),
        )
        analysis_id = cur.lastrowid
        conn.executemany(
            """INSERT INTO findings
               (analysis_id, category, severity, title, explanation, fix, metric, baseline, layer, evidence)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    analysis_id, f.category, f.severity, f.title, f.explanation, f.fix,
                    f.metric, f.baseline, f.layer, dumps([e.to_dict() for e in f.evidence]),
                )
                for f in analysis.findings
            ],
        )
    return doc_id, analysis_id


def _run(text: str, content_type: str, use_oracle: bool = True) -> Analysis:
    """Analyze against the active project's baselines (set in the UI's project picker)."""
    content_type = content_type if content_type in CONTENT_TYPES else "generic"
    return engine.analyze(
        text,
        content_type,
        baseline_overrides=store.load_baseline_overrides(content_type, projects.active_id()),
        use_oracle=use_oracle,
    )


def _open(path) -> None:
    """Open a report in the default browser. `webbrowser` dispatches per platform,
    where hardcoding macOS's `open` would silently do nothing on Windows or Linux."""
    try:
        webbrowser.open(Path(path).resolve().as_uri())
    except Exception:
        pass


def _findings_digest(analysis: Analysis, limit: int = 12) -> list[dict]:
    out = []
    for f in analysis.findings[:limit]:
        out.append(
            {
                "severity": f.severity,
                "category": f.category,
                "title": f.title,
                "why_detectors_catch_it": f.explanation,
                "fix": f.fix,
                "examples": [e.text[:100] for e in f.evidence[:5]],
                "occurrences": len(f.evidence),
            }
        )
    return out


# --- tools ------------------------------------------------------------------

@mcp.tool()
def analyze(
    text: str = "",
    file_path: str = "",
    content_type: str = "generic",
    open_report: bool = False,
    use_oracle: bool = True,
) -> dict[str, Any]:
    """Score content the way AI detectors do and explain, sentence by sentence, why it would flag.

    Runs three local layers — rule-based stylometry, statistical metrics measured against
    human baselines, and a local perplexity oracle — and returns a ranked list of findings.
    Every finding names the evidence, why detectors react to it, and the specific fix.

    Nothing is sent off this machine and no LLM is called. Writes a standalone HTML report
    with a sentence heatmap to ~/.humanizer/reports/.

    Args:
        text: The content to analyze. Provide this or file_path.
        file_path: Path to a .md, .txt, or .docx file to analyze instead.
        content_type: One of blog, email, linkedin, newsletter, proposal, docs, generic.
            Baselines differ by type — marketing copy is allowed vocabulary a memo is not.
        open_report: Open the HTML report in the browser when done.
        use_oracle: Run the local perplexity model. Set false for a faster rules-only pass.
    """
    raw, source = io.load(text or None, file_path or None)
    cleaned, removed = io.clean(raw)
    analysis = _run(raw, content_type, use_oracle)
    doc_id, analysis_id = _save_analysis(analysis, source)
    path = report_html.write(analysis, name=source, title=f"Analysis — {source}")
    if open_report:
        _open(path)

    return {
        "risk": analysis.risk,
        "risk_band": engine.risk_band(analysis.risk),
        "word_count": analysis.metrics.word_count,
        "content_type": analysis.content_type,
        "counts_by_severity": analysis.severity_counts(),
        "findings": _findings_digest(analysis, limit=15),
        "total_findings": len(analysis.findings),
        "oracle": analysis.oracle.to_dict() | {"sentences": len(analysis.oracle.sentences)},
        "baseline_calibrated": analysis.baselines.is_calibrated,
        "tamper_markers_found": removed,
        "cleaned_text_available": bool(removed),
        "cleaned_text": cleaned if removed else "",
        "report_path": str(path),
        "document_id": doc_id,
        "analysis_id": analysis_id,
        "detectors": detectors.status(),
        "next_step": (
            "Call humanize() with the same text to get a grounded rewrite brief, then write the "
            "rewrite yourself and call verify_rewrite()."
        ),
    }


@mcp.tool()
def humanize(
    text: str = "",
    file_path: str = "",
    content_type: str = "generic",
    strength: str = "standard",
    seo_keywords: str = "",
) -> dict[str, Any]:
    """Produce a knowledge-base-grounded rewrite brief for AI-drafted content.

    IMPORTANT — how this tool works: it does NOT rewrite the text. It analyzes the content,
    extracts a meaning contract per section, retrieves voice exemplars and real facts from the
    local knowledge base, and turns this document's own findings into negative constraints.
    It returns all of that as `instructions`.

    YOU then write the rewrite following those instructions, and call verify_rewrite() to check
    it. This inversion is deliberate: the analysis is deterministic and local, the writing is
    yours, and nothing is billed to an API.

    Follow the returned `instructions` verbatim. Do not paraphrase the original — regenerate each
    section from its meaning contract, because unguided paraphrasing measurably increases
    detectability rather than reducing it.

    Args:
        text: The content to rewrite. Provide this or file_path.
        file_path: Path to a .md, .txt, or .docx file instead.
        content_type: One of blog, email, linkedin, newsletter, proposal, docs, generic.
        strength: 'light' (sentence-level fixes only), 'standard' (re-flow paragraphs, inject
            facts), or 'deep' (re-outline sections; only the meaning contract survives).
        seo_keywords: Optional comma-separated keywords that must survive the rewrite.
    """
    raw, source = io.load(text or None, file_path or None)
    analysis = _run(raw, content_type)
    keywords = [k.strip() for k in seo_keywords.split(",") if k.strip()] or None
    brief = brief_mod.build(analysis, strength=strength, seo_keywords=keywords)
    path = report_html.write(analysis, name=source, title=f"Pre-rewrite analysis — {source}")

    return {
        "risk_before": analysis.risk,
        "risk_band": engine.risk_band(analysis.risk),
        "strength": brief.strength,
        "content_type": analysis.content_type,
        "kb_warning": brief.kb_warning,
        "sections": len(brief.sections),
        "banned_words": brief.banned_words,
        "report_path": str(path),
        "instructions": brief.instructions,
        "what_to_do_now": (
            "Write the full rewrite following `instructions`, then call verify_rewrite(original=…, "
            "rewrite=…). Report the before/after numbers honestly, including anything that still flags."
        ),
    }


@mcp.tool()
def verify_rewrite(
    original: str,
    rewrite: str,
    content_type: str = "generic",
    strength: str = "standard",
    open_report: bool = False,
) -> dict[str, Any]:
    """Check a rewrite: re-score it, and gate it on meaning, facts, and readability.

    Re-runs the full analyzer on the rewrite and compares against the original, then applies
    quality gates that catch the ways rewrites go wrong even when the score improves:
    meaning drift, dropped numbers or quotes, invented statistics with no knowledge-base
    source, prose flattened to elementary reading level, and banned terms.

    Writes an HTML report with a word-level diff. If `passed` is false, fix only the sections
    named and verify again; stop after three attempts and report what still flags.

    Args:
        original: The original text, exactly as passed to humanize().
        rewrite: Your rewritten version.
        content_type: Same content type used for the analysis.
        strength: The strength you rewrote at. This scales the drift tolerance — a deep
            rework is expected to move the wording, a light touch is not.
        open_report: Open the diff report in the browser.
    """
    before = _run(original, content_type)
    after = _run(rewrite, content_type)
    gates, summary = gates_mod.check(original, rewrite, content_type, strength)

    path = report_html.write(
        before,
        name="verify",
        title="Rewrite verification",
        rewrite=rewrite,
        rewrite_analysis=after,
        gates=gates,
    )
    if open_report:
        _open(path)

    with connect() as conn:
        conn.execute(
            """INSERT INTO rewrites (document_id, analysis_id, settings, output_text, quality_report, status, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (
                None, None, dumps({"content_type": content_type}), rewrite,
                dumps({"gates": [g.to_dict() for g in gates], "summary": summary}),
                "passed" if summary["passed"] else "failed", now(),
            ),
        )

    remaining = [
        {"severity": f.severity, "title": f.title, "fix": f.fix, "examples": [e.text[:80] for e in f.evidence[:3]]}
        for f in after.findings
        if f.severity in ("critical", "high")
    ][:10]

    return {
        "passed": summary["passed"],
        "risk_before": before.risk,
        "risk_after": after.risk,
        "risk_change": before.risk - after.risk,
        "gates": [g.to_dict() for g in gates],
        "critical_failures": summary["critical_failures"],
        "warnings": summary["warnings"],
        "still_flagged": remaining,
        "oracle_before": round(before.oracle.ratio, 3) if before.oracle.available else None,
        "oracle_after": round(after.oracle.ratio, 3) if after.oracle.available else None,
        "report_path": str(path),
        "honesty_note": (
            "These are local scores. They approximate what commercial classifiers measure but are "
            "not a substitute for one. Do not describe this output as 'undetectable'."
        ),
    }


@mcp.tool()
def kb_add_exemplar(
    text: str = "",
    file_path: str = "",
    content_type: str = "generic",
    title: str = "",
    author: str = "",
) -> dict[str, Any]:
    """Add a piece of human-written content to the knowledge base as a voice exemplar.

    Exemplars do two jobs: they are retrieved as few-shot style anchors during rewriting, and
    they are measured to replace the shipped statistical baselines with your own. Five sources
    per content type unlocks measured baselines; twenty is the target for good voice matching.

    Only add writing you would be happy to have imitated.

    Args:
        text: The human-written content. Provide this or file_path.
        file_path: Path to a .md, .txt, or .docx file instead.
        content_type: blog, email, linkedin, newsletter, proposal, docs, or generic.
        title: Optional label shown when this exemplar is retrieved.
        author: Optional author name.
    """
    raw, source = io.load(text or None, file_path or None)
    result = store.add_exemplar(
        raw, content_type, title=title or source, author=author or None
    )
    return result | {"kb": store.kb_stats()}


@mcp.tool()
def kb_add_fact(statement: str, source: str, as_of_date: str = "", tags: str = "") -> dict[str, Any]:
    """Add an atomic, sourced fact the rewriter may use to replace generic filler.

    This is the highest-leverage thing in the knowledge base. Replacing "many companies struggle
    with onboarding" with a real number from a real project is what actually moves both detection
    scores and quality — synonym-swapping does not.

    Args:
        statement: One self-contained fact. "Onboarding time dropped from 11 days to 3 after the
            Acme migration" — not "onboarding improved".
        source: Where it came from, so the rewrite can cite it.
        as_of_date: YYYY-MM or YYYY-MM-DD. Facts older than 18 months are surfaced as stale and
            excluded from rewrite briefs rather than used silently.
        tags: Optional comma-separated tags.
    """
    result = store.add_fact(statement, source, as_of_date or None, tags)
    return result | {"total_facts": store.kb_stats()["facts"]}


@mcp.tool()
def kb_set_style(kind: str, key: str, value: str, content_type: str = "", note: str = "") -> dict[str, Any]:
    """Set a house style rule. Rules become hard constraints in every rewrite brief.

    Args:
        kind: One of 'terminology' (key = word to avoid, value = word to use instead),
            'banned' (key = the banned word, value = why), 'tone' (key = attribute,
            value = description), 'pillar' (key = pillar name, value = the message), or
            'channel_rule' (key = rule name, value = the rule).
        key: See kind.
        value: See kind.
        content_type: Leave empty to apply everywhere, or scope to one content type.
        note: Optional explanation shown alongside the rule.
    """
    result = store.set_style(kind, key, value, content_type or None, note)
    return result | {"style": {k: len(v) for k, v in store.get_style(content_type or None).items()}}


@mcp.tool()
def kb_status() -> dict[str, Any]:
    """Report what is in the knowledge base and whether it is ready to support rewriting.

    Call this before relying on humanize() output. An empty knowledge base produces rewrites
    with no voice anchor and no real facts to inject, which read generic and may still flag.
    """
    project_id = projects.active_id()
    stats = store.kb_stats(project_id)
    return stats | {
        "style_rules_detail": {k: len(v) for k, v in store.get_style().items()},
        "projects": projects.listing(),
        "directories": [
            {
                "path": s["path"],
                "content_type": s["content_type"],
                "files": s["files"],
                "chunks": s["chunks"],
                "last_scanned_at": s["last_scanned_at"],
                "exists": s["exists"],
            }
            for s in sources.sources_for(project_id)
        ],
        "data_dir": str(DATA_DIR),
        "detectors": detectors.status(),
        "engine_version": ENGINE_VERSION,
    }


@mcp.tool()
def kb_projects(activate: str = "") -> dict[str, Any]:
    """List knowledge-base projects, or switch which one is active.

    Every other tool operates on the active project. The active project is shared with the
    web UI, so switching it here changes what the UI shows and vice versa.

    Args:
        activate: Optional project name or id to make active. Leave empty to just list.
    """
    if activate:
        projects.set_active(projects.resolve(activate))
    active = projects.active_id()
    return {
        "active_project": active,
        "projects": projects.listing(),
        "directories": [
            {"path": s["path"], "content_type": s["content_type"], "files": s["files"]}
            for s in sources.sources_for(active)
        ],
    }


@mcp.tool()
def kb_scan(force: bool = False) -> dict[str, Any]:
    """Re-index the active project's registered directories.

    Files are read in place; nothing in your directories is modified. Unchanged files are
    skipped by mtime and size, so re-scanning a large directory is fast after the first pass.

    Args:
        force: Re-index every file even if it looks unchanged.
    """
    project_id = projects.active_id()
    results = sources.scan_project(project_id, force=force)
    return {
        "project_id": project_id,
        "scans": results,
        "totals": {
            key: sum(r[key] for r in results)
            for key in ("indexed", "updated", "unchanged", "skipped", "removed", "errors", "chunks")
        },
        "next_step": "Run kb_calibrate to measure baselines from the newly indexed writing.",
    }


@mcp.tool()
def kb_calibrate() -> dict[str, Any]:
    """Recompute human baselines from the exemplars in the knowledge base.

    This is what makes "too uniform" or "em-dash heavy" mean *compared to how we write* rather
    than compared to a generic corpus. Run it after adding exemplars. Content types with fewer
    than five exemplar sources keep the shipped defaults.
    """
    return store.recompute_baselines()


@mcp.tool()
def kb_search(query: str, content_type: str = "generic", k: int = 5) -> dict[str, Any]:
    """Search the knowledge base for voice exemplars and facts matching a query.

    Useful for checking what the rewriter would retrieve for a given section before running it.

    Args:
        query: What to search for.
        content_type: Restrict exemplar search to this content type.
        k: How many results of each kind.
    """
    return {
        "exemplars": store.retrieve_exemplars(query, content_type, k),
        "facts": store.retrieve_facts(query, k),
        "embedding_backend": embed.backend_note(),
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
