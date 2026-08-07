"""Command line entry point — for batch work outside a Claude Code conversation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from humanizer import io
from humanizer.analysis import engine
from humanizer.kb import store
from humanizer.report import html as report_html


def _analyze(args) -> int:
    text, source = io.load(None, args.path)
    analysis = engine.analyze(
        text,
        args.type,
        baseline_overrides=store.load_baseline_overrides(args.type),
        use_oracle=not args.no_oracle,
    )
    path = report_html.write(analysis, name=source, title=f"Analysis — {source}")

    if args.json:
        print(json.dumps(analysis.to_dict(include_evidence=False), indent=2))
    else:
        print(f"\n  {source}")
        print(f"  risk {analysis.risk}/100 — {engine.risk_band(analysis.risk)}")
        print(f"  {analysis.metrics.word_count} words, {analysis.metrics.sentence_count} sentences\n")
        for f in analysis.findings[:args.limit]:
            print(f"  [{f.severity:<8}] {f.title}")
            print(f"             fix: {f.fix[:110]}")
        if len(analysis.findings) > args.limit:
            print(f"\n  … {len(analysis.findings) - args.limit} more findings in the report")
        print(f"\n  report: {path}\n")
    return 0


def _ui(args) -> int:
    from humanizer.web.app import serve

    serve(port=args.port, open_browser=not args.no_open)
    return 0


def _projects(args) -> int:
    from humanizer.kb import projects

    if args.create:
        print(json.dumps(projects.create(args.create), indent=2))
    if args.use:
        projects.set_active(projects.resolve(args.use))
    for p in projects.listing():
        mark = "*" if p["active"] else " "
        print(f" {mark} [{p['id']}] {p['name']:<24} {p['sources']} dirs, {p['chunks']} chunks, {p['facts']} facts")
    return 0


def _source(args) -> int:
    from humanizer.kb import projects, sources

    project_id = projects.resolve(args.project)
    if args.add:
        info = sources.register(project_id, args.add, args.type)
        print(f"  registered {info['path']} as {info['content_type']}")
    total = {"indexed": 0, "updated": 0, "unchanged": 0, "skipped": 0, "errors": 0}
    for result in sources.scan_project(project_id, force=args.force):
        print(f"  {result['path']}: +{result['indexed']} new, {result['updated']} updated, "
              f"{result['unchanged']} unchanged, {result['skipped']} skipped, {result['errors']} errors")
        for k in total:
            total[k] += result[k]
    print(f"\n  totals: {total}\n  run `humanizer calibrate` to update baselines.\n")
    return 0


def _kb_add(args) -> int:
    paths = [Path(p) for p in args.paths]
    total = 0
    for path in paths:
        if path.is_dir():
            files = [f for f in sorted(path.iterdir()) if f.suffix.lower() in (".md", ".txt", ".docx")]
        else:
            files = [path]
        for f in files:
            text, source = io.load(None, str(f))
            result = store.add_exemplar(text, args.type, title=source)
            total += result.get("added", 0)
            print(f"  {source}: {result.get('added', 0)} chunks {result.get('reason', '')}")
    print(f"\n  {total} chunks added. Run `humanizer calibrate` to update baselines.\n")
    return 0


def _fact(args) -> int:
    print(json.dumps(store.add_fact(args.statement, args.source, args.date, args.tags), indent=2))
    return 0


def _calibrate(_args) -> int:
    print(json.dumps(store.recompute_baselines(), indent=2))
    return 0


def _status(_args) -> int:
    print(json.dumps(store.kb_stats(), indent=2))
    return 0


def main() -> int:
    # Findings contain arrows, multiplication signs, and em-dashes. Windows consoles
    # often default to a legacy code page (cp1252) that cannot encode them, which
    # turns a successful analysis into a UnicodeEncodeError at print time.
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(prog="humanizer", description="Local content analysis and rewriting")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="analyze a file and write an HTML report")
    p.add_argument("path")
    p.add_argument("--type", default="generic")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-oracle", action="store_true", help="skip the local perplexity model")
    p.set_defaults(func=_analyze)

    p = sub.add_parser("ui", help="open the local web UI")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="don't open a browser")
    p.set_defaults(func=_ui)

    p = sub.add_parser("projects", help="list, create, or switch projects")
    p.add_argument("--create", metavar="NAME")
    p.add_argument("--use", metavar="NAME_OR_ID")
    p.set_defaults(func=_projects)

    p = sub.add_parser("source", help="register a KB directory and scan it")
    p.add_argument("--add", metavar="PATH", help="directory to register")
    p.add_argument("--type", default="generic")
    p.add_argument("--project", default=None)
    p.add_argument("--force", action="store_true", help="re-index every file")
    p.set_defaults(func=_source)

    p = sub.add_parser("add", help="add exemplar files or a directory to the knowledge base")
    p.add_argument("paths", nargs="+")
    p.add_argument("--type", default="generic")
    p.set_defaults(func=_kb_add)

    p = sub.add_parser("fact", help="add a sourced fact")
    p.add_argument("statement")
    p.add_argument("source")
    p.add_argument("--date", default="")
    p.add_argument("--tags", default="")
    p.set_defaults(func=_fact)

    p = sub.add_parser("calibrate", help="recompute baselines from exemplars")
    p.set_defaults(func=_calibrate)

    p = sub.add_parser("status", help="show knowledge base status")
    p.set_defaults(func=_status)

    p = sub.add_parser("serve", help="run the MCP server on stdio")
    p.set_defaults(func=lambda _a: (__import__("humanizer.server", fromlist=["main"]).main(), 0)[1])

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
