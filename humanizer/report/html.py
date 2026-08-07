"""Render an Analysis (and optionally a rewrite diff) to a standalone HTML file."""

from __future__ import annotations

import difflib
import html
import re
from datetime import datetime
from pathlib import Path

from humanizer.analysis.baselines import DIRECTION
from humanizer.analysis.engine import Analysis, risk_band
from humanizer.config import REPORT_DIR, ensure_dirs

CSS = """
:root{--bg:#fbfbfa;--fg:#1a1a19;--muted:#6b6b66;--line:#e4e4e0;--card:#fff;
--crit:#b4232a;--high:#c2610a;--med:#8a7415;--low:#5a6b75;--ok:#2c6e49;--accent:#3d5a80;}
@media (prefers-color-scheme:dark){:root{--bg:#16161a;--fg:#e8e8e6;--muted:#9a9a95;
--line:#2c2c33;--card:#1d1d22;--crit:#ff7b76;--high:#f0a35e;--med:#d9c86a;--low:#9ab3c4;
--ok:#6cc99a;--accent:#8fb3d9;}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.6 ui-sans-serif,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
.wrap{max-width:960px;margin:0 auto;padding:40px 24px 96px}
h1{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}
h2{font-size:20px;margin:44px 0 14px;padding-bottom:8px;border-bottom:1px solid var(--line)}
h3{font-size:15px;margin:24px 0 8px}
.sub{color:var(--muted);font-size:14px;margin:0 0 28px}
.gauge{display:flex;align-items:baseline;gap:14px;margin:22px 0 8px}
.score{font-size:52px;font-weight:650;line-height:1;letter-spacing:-.03em}
.band{font-size:15px;color:var(--muted)}
.bar{height:8px;border-radius:4px;background:var(--line);overflow:hidden;margin:14px 0 6px}
.bar>i{display:block;height:100%;border-radius:4px}
.pills{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}
.pill{font-size:12.5px;padding:3px 10px;border-radius:999px;border:1px solid var(--line);
background:var(--card);color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:12px 0}
.finding{border-left:3px solid var(--line)}
.finding.critical{border-left-color:var(--crit)}
.finding.high{border-left-color:var(--high)}
.finding.medium{border-left-color:var(--med)}
.finding.low{border-left-color:var(--low)}
.ftitle{font-weight:600;display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
.tag{font-size:11px;text-transform:uppercase;letter-spacing:.07em;padding:2px 7px;
border-radius:4px;border:1px solid currentColor;font-weight:600}
.tag.critical{color:var(--crit)}.tag.high{color:var(--high)}
.tag.medium{color:var(--med)}.tag.low{color:var(--low)}
.cat{font-size:12px;color:var(--muted)}
.why{margin:9px 0;font-size:14.5px}
.fix{margin:9px 0 0;font-size:14.5px;padding:9px 12px;border-radius:7px;
background:color-mix(in srgb,var(--ok) 10%,transparent);border:1px solid color-mix(in srgb,var(--ok) 28%,transparent)}
.fix b{color:var(--ok)}
.ev{margin-top:10px;font-size:13px;color:var(--muted)}
.ev code{background:color-mix(in srgb,var(--fg) 7%,transparent);padding:1px 5px;border-radius:4px;
font-size:12.5px;color:var(--fg);display:inline-block;margin:2px 4px 2px 0;max-width:100%;
overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;font-size:14px;margin:8px 0}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line)}
th{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);font-weight:600}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.warn{color:var(--high);font-weight:600}
.heat{white-space:pre-wrap;font-size:15px;line-height:1.85;overflow-wrap:anywhere}
.heat .s{border-radius:3px;padding:1px 0}
.heat mark{background:color-mix(in srgb,var(--crit) 24%,transparent);color:inherit;
border-bottom:1.5px solid var(--crit);border-radius:2px;padding:0 1px}
.legend{display:flex;gap:6px;align-items:center;font-size:12.5px;color:var(--muted);margin:6px 0 16px}
.legend i{display:inline-block;width:26px;height:10px;border-radius:2px}
.diff{font-size:14.5px;line-height:1.8;white-space:pre-wrap;overflow-wrap:anywhere}
.diff del{background:color-mix(in srgb,var(--crit) 18%,transparent);text-decoration:line-through;
text-decoration-color:var(--crit);border-radius:2px;padding:0 2px}
.diff ins{background:color-mix(in srgb,var(--ok) 20%,transparent);text-decoration:none;
border-radius:2px;padding:0 2px}
.gate{display:flex;gap:12px;align-items:flex-start;padding:11px 0;border-bottom:1px solid var(--line)}
.gate:last-child{border-bottom:0}
.dot{flex:0 0 auto;width:9px;height:9px;border-radius:50%;margin-top:7px}
.dot.pass{background:var(--ok)}.dot.fail{background:var(--crit)}
.gname{font-weight:600;font-size:14px}
.gdetail{font-size:14px;color:var(--muted)}
.note{font-size:13.5px;color:var(--muted);border-left:2px solid var(--line);padding-left:12px;margin:14px 0}
.scroll{overflow-x:auto}
footer{margin-top:56px;padding-top:16px;border-top:1px solid var(--line);
font-size:12.5px;color:var(--muted)}
"""

METRIC_LABELS = {
    "ai_words_per_1k": "AI-typical words / 1k",
    "construction_per_1k": "AI constructions / 1k",
    "em_dash_per_1k": "Em-dashes / 1k",
    "sentence_len_std": "Sentence-length spread (σ)",
    "mean_sentence_len": "Mean sentence length",
    "para_len_cv": "Paragraph-length variation",
    "common_opener_ratio": "Generic sentence openers",
    "transition_per_1k": "Discourse markers / 1k",
    "bullet_ratio": "Bullet paragraphs",
    "bold_per_1k": "Bold phrases / 1k",
    "trigram_repeat_ratio": "Repeated 3-grams",
}


def _esc(s: str) -> str:
    return html.escape(s, quote=False)


def _risk_color(risk: int) -> str:
    if risk >= 70:
        return "var(--crit)"
    if risk >= 40:
        return "var(--high)"
    if risk >= 20:
        return "var(--med)"
    return "var(--ok)"


def _heatmap(analysis: Analysis) -> str:
    """Original text with per-sentence heat and evidence spans marked."""
    text = analysis.text
    spans: list[tuple[int, int]] = []
    for f in analysis.findings:
        for e in f.evidence:
            if e.end > e.start:
                spans.append((e.start, e.end))
    spans.sort()
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    out: list[str] = []
    cursor = 0
    for sent in analysis.doc.sentences:
        if sent.start > cursor:
            out.append(_esc(text[cursor:sent.start]))
        heat = analysis.sentence_heat.get(sent.index, 0.0)
        alpha = round(min(heat, 1.0) * 0.42, 3)
        style = (
            f' style="background:color-mix(in srgb,var(--crit) {int(alpha*100)}%,transparent)"'
            if alpha > 0.02
            else ""
        )
        body: list[str] = []
        pos = sent.start
        for start, end in merged:
            if end <= sent.start or start >= sent.end:
                continue
            a, b = max(start, sent.start), min(end, sent.end)
            if a > pos:
                body.append(_esc(text[pos:a]))
            body.append(f"<mark>{_esc(text[a:b])}</mark>")
            pos = b
        if pos < sent.end:
            body.append(_esc(text[pos:sent.end]))
        out.append(f'<span class="s"{style}>{"".join(body)}</span>')
        cursor = sent.end
    if cursor < len(text):
        out.append(_esc(text[cursor:]))
    return "".join(out)


def _metrics_table(analysis: Analysis) -> str:
    rows = []
    m = analysis.metrics.to_dict()
    for metric, label in METRIC_LABELS.items():
        base = analysis.baselines.get(metric)
        if base is None or metric not in m:
            continue
        value = float(m[metric])
        ratio = base.ratio(value)
        direction = DIRECTION.get(metric, 1)
        flag = ""
        if direction != 0 and ratio >= 1.4:
            flag = ' class="warn"'
        arrow = {1: "higher is more AI-like", -1: "lower is more AI-like", 0: "informational"}[direction]
        rows.append(
            f"<tr><td>{label}<br><span class='cat'>{arrow}</span></td>"
            f"<td class='num'{flag}>{value:.2f}</td>"
            f"<td class='num'>{base.mean:.2f} ± {base.std:.2f}</td>"
            f"<td class='num'{flag}>{'—' if direction == 0 else f'{ratio:.1f}×'}</td>"
            f"<td class='cat'>{base.source}</td></tr>"
        )
    return (
        "<div class='scroll'><table><thead><tr><th>Metric</th><th class='num'>This text</th>"
        "<th class='num'>Human baseline</th><th class='num'>Ratio</th><th>Baseline from</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _findings_html(analysis: Analysis) -> str:
    if not analysis.findings:
        return "<div class='card'>No findings. Nothing in this text tripped a rule, a statistic, or the local oracle.</div>"
    blocks = []
    for f in analysis.findings:
        ev = ""
        if f.evidence:
            chips = " ".join(
                f"<code>{_esc(e.text[:90])}</code>" + (f" <span class='cat'>{_esc(e.note)}</span>" if e.note else "")
                for e in f.evidence[:14]
            )
            more = (
                f" <span class='cat'>+{len(f.evidence) - 14} more</span>"
                if len(f.evidence) > 14
                else ""
            )
            ev = f"<div class='ev'>{chips}{more}</div>"
        blocks.append(
            f"<div class='card finding {f.severity}'>"
            f"<div class='ftitle'><span class='tag {f.severity}'>{f.severity}</span>"
            f"<span>{_esc(f.title)}</span>"
            f"<span class='cat'>{f.category} · {f.layer}</span></div>"
            f"<div class='why'>{_esc(f.explanation)}</div>"
            f"<div class='fix'><b>Fix:</b> {_esc(f.fix)}</div>"
            f"{ev}</div>"
        )
    return "".join(blocks)


def _word_diff(original: str, rewrite: str) -> str:
    a = re.findall(r"\S+\s*", original)
    b = re.findall(r"\S+\s*", rewrite)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(_esc("".join(a[i1:i2])))
        elif op == "delete":
            out.append(f"<del>{_esc(''.join(a[i1:i2]))}</del>")
        elif op == "insert":
            out.append(f"<ins>{_esc(''.join(b[j1:j2]))}</ins>")
        else:
            out.append(f"<del>{_esc(''.join(a[i1:i2]))}</del><ins>{_esc(''.join(b[j1:j2]))}</ins>")
    return "".join(out)


def _oracle_html(analysis: Analysis) -> str:
    o = analysis.oracle
    if not o.available:
        return (
            "<div class='note'><b>Local oracle unavailable.</b> "
            f"{_esc(o.reason)}<br>Rule and statistical layers ran normally; only the "
            "perplexity layer is missing.</div>"
        )
    from humanizer.analysis.oracle import interpret

    return (
        "<div class='card'>"
        f"<table><tbody>"
        f"<tr><td>Mean surprise per token (log perplexity)</td><td class='num'>{o.mean_nll:.3f}</td></tr>"
        f"<tr><td>Perplexity</td><td class='num'>{o.perplexity:.1f}</td></tr>"
        f"<tr><td>Surprise / expected-uncertainty ratio</td><td class='num'>{o.ratio:.3f}</td></tr>"
        f"<tr><td>Model</td><td class='num'>{_esc(o.model)}</td></tr>"
        f"</tbody></table>"
        f"<div class='why'>{_esc(interpret(o.mean_nll, o.ratio, o.calibration))}</div>"
        "<div class='note'>A local approximation of the statistical property commercial "
        "classifiers are built on — not a detector score. Higher surprise means text a "
        "language model would not itself have produced. Absolute values are only meaningful "
        "against a human reference, so add exemplars and run <code>kb_calibrate</code> to "
        "measure this against your own writing rather than provisional defaults.</div>"
        "</div>"
    )


def render(
    analysis: Analysis,
    *,
    title: str = "Humanizer report",
    rewrite: str | None = None,
    rewrite_analysis: Analysis | None = None,
    gates: list | None = None,
) -> str:
    risk = analysis.risk
    counts = analysis.severity_counts()
    pills = " ".join(
        f"<span class='pill'>{v} {k}</span>" for k, v in counts.items() if v
    )
    calib = (
        "baselines measured from your own exemplars"
        if analysis.baselines.is_calibrated
        else "baselines are shipped defaults — add exemplars to calibrate against your own writing"
    )

    delta = ""
    if rewrite_analysis is not None:
        change = analysis.risk - rewrite_analysis.risk
        arrow = "↓" if change > 0 else ("↑" if change < 0 else "→")
        delta = (
            f"<div class='gauge'><div class='score' style='color:{_risk_color(rewrite_analysis.risk)}'>"
            f"{rewrite_analysis.risk}</div><div class='band'>after rewrite &nbsp;{arrow} "
            f"{abs(change)} points<br><span class='cat'>{_esc(risk_band(rewrite_analysis.risk))}</span>"
            f"</div></div>"
        )

    gates_html = ""
    if gates:
        rows = "".join(
            f"<div class='gate'><span class='dot {'pass' if g.passed else 'fail'}'></span>"
            f"<div><div class='gname'>{_esc(g.name.replace('_', ' '))}</div>"
            f"<div class='gdetail'>{_esc(g.detail)}</div></div></div>"
            for g in gates
        )
        gates_html = f"<h2>Quality gates</h2><div class='card'>{rows}</div>"

    diff_html = ""
    if rewrite is not None:
        diff_html = (
            "<h2>Diff</h2><div class='legend'>"
            "<i style='background:color-mix(in srgb,var(--crit) 18%,transparent)'></i> removed &nbsp; "
            "<i style='background:color-mix(in srgb,var(--ok) 20%,transparent)'></i> added</div>"
            f"<div class='card diff'>{_word_diff(analysis.text, rewrite)}</div>"
        )

    after_findings = ""
    if rewrite_analysis is not None:
        after_findings = (
            "<h2>Findings remaining after rewrite</h2>" + _findings_html(rewrite_analysis)
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>{_esc(title)}</h1>
<p class="sub">{analysis.metrics.word_count} words · {analysis.metrics.sentence_count} sentences ·
content type <b>{_esc(analysis.content_type)}</b> ·
generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · engine {analysis.engine_version}</p>

<div class="gauge">
  <div class="score" style="color:{_risk_color(risk)}">{risk}</div>
  <div class="band">risk score / 100<br><span class="cat">{_esc(risk_band(risk))}</span></div>
</div>
<div class="bar"><i style="width:{risk}%;background:{_risk_color(risk)}"></i></div>
{delta}
<div class="pills">{pills}</div>
<div class="note">This score is a local composite of rule, statistical, and perplexity signals.
It is not a commercial detector score and should not be reported as one. {_esc(calib)}.</div>

{gates_html}

<h2>Findings</h2>
{_findings_html(analysis)}

<h2>Local oracle</h2>
{_oracle_html(analysis)}

<h2>Metrics vs human baseline</h2>
{_metrics_table(analysis)}

<h2>Heatmap</h2>
<div class="legend"><i style="background:color-mix(in srgb,var(--crit) 10%,transparent)"></i>
<i style="background:color-mix(in srgb,var(--crit) 25%,transparent)"></i>
<i style="background:color-mix(in srgb,var(--crit) 40%,transparent)"></i>
&nbsp;sentence-level signal density; <mark>highlighted</mark> spans are specific evidence</div>
<div class="card heat">{_heatmap(analysis)}</div>

{diff_html}
{after_findings}

<footer>Humanizer — local analysis only. No text left this machine.</footer>
</div></body></html>"""


def write(
    analysis: Analysis,
    *,
    name: str | None = None,
    title: str = "Humanizer report",
    rewrite: str | None = None,
    rewrite_analysis: Analysis | None = None,
    gates: list | None = None,
) -> Path:
    ensure_dirs()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "report").lower()).strip("-")[:48] or "report"
    path = REPORT_DIR / f"{stamp}-{slug}.html"
    path.write_text(
        render(
            analysis,
            title=title,
            rewrite=rewrite,
            rewrite_analysis=rewrite_analysis,
            gates=gates,
        ),
        encoding="utf-8",
    )
    return path
