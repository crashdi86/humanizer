"""Step 2–3: assemble the grounded rewrite brief.

This is the hinge of the whole local design. The server does not call a model; it
produces the exact instruction set a capable model needs — meaning contract,
voice exemplars, real facts, style rules, and the document's own findings turned
into negative constraints — and hands it to the agent that is already running.

That inversion is what makes the tool free to operate: the generation happens in
the Claude Code session the user is already paying for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from humanizer.analysis.engine import Analysis
from humanizer.analysis.lexicon import AI_WORDS
from humanizer.kb import store
from humanizer.rewrite.contract import SectionContract, build as build_contracts

STRENGTH = {
    "light": (
        "LIGHT TOUCH — sentence-level repair only. Keep every paragraph break, every heading, "
        "and the order of ideas exactly as they are. Fix flagged spans in place."
    ),
    "standard": (
        "STANDARD — re-flow paragraphs freely within each section, rewrite openers and closers, "
        "and replace generic claims with facts from the knowledge base. Keep the section order "
        "and headings."
    ),
    "deep": (
        "DEEP REWORK — re-outline each section from scratch. Only the meaning contract has to "
        "survive; structure, paragraph count, and ordering inside a section are all yours to change. "
        "Headings may be rewritten but not dropped."
    ),
}


@dataclass
class Brief:
    strength: str
    content_type: str
    risk: int
    global_constraints: list[str] = field(default_factory=list)
    banned_words: list[str] = field(default_factory=list)
    style_rules: list[str] = field(default_factory=list)
    sections: list[dict] = field(default_factory=list)
    kb_warning: str = ""
    project_name: str = ""
    instructions: str = ""

    def to_dict(self) -> dict:
        return {
            "strength": self.strength,
            "content_type": self.content_type,
            "project_name": self.project_name,
            "risk_before": self.risk,
            "global_constraints": self.global_constraints,
            "banned_words": self.banned_words,
            "style_rules": self.style_rules,
            "kb_warning": self.kb_warning,
            "sections": self.sections,
            "instructions": self.instructions,
        }


def _global_constraints(analysis: Analysis) -> list[str]:
    """Turn this document's own findings into negative constraints (spec §7 step 3)."""
    m = analysis.metrics
    out: list[str] = [
        "Regenerate from meaning — do not paraphrase. Reconstructing a sentence from its point "
        "beats swapping its words: unguided paraphrase measurably increases detectability "
        "(arXiv 2506.07001), because it preserves the underlying rhythm and structure.",
    ]

    lo = max(4, m.sentence_len_min)
    out.append(
        f"Vary sentence length deliberately across roughly 4–38 words. The draft sits at "
        f"{m.mean_sentence_len:.0f}±{m.sentence_len_std:.1f} (range {lo}–{m.sentence_len_max}); "
        "every paragraph should contain at least one sentence noticeably shorter than its neighbours."
    )

    categories = {f.category for f in analysis.findings}
    if "structure" in categories:
        out.append(
            "No section may end with a sentence that summarizes the section. End on the most "
            "specific detail instead."
        )
        out.append("Do not open any section with a scene-setting abstraction about the industry or the era.")
    if "repetition" in categories:
        top = m.opener_counts.most_common(3)
        if top:
            words = ", ".join(f"'{w}'" for w, _ in top)
            out.append(f"No more than two sentences in the whole piece may begin with any of: {words}.")
    if m.em_dash_per_1k > 3:
        out.append(
            "Cut em-dashes to at most two in the entire piece, and repair them differently each "
            "time — do not replace every dash with the same construction."
        )
    if "perplexity" in categories:
        out.append(
            "Raise specificity with real information, not with unusual word choices. Every "
            "paragraph should gain at least one concrete anchor: a number, a date, a name, a "
            "product behaviour, or a first-person observation."
        )
    out.append(
        "Never invent a specific. If a claim needs a number or a source and the knowledge base "
        "does not supply one, write the sentence without it and mark the gap as [NEEDS FACT]."
    )
    words = m.word_count
    out.append(
        f"Keep the finished piece between {int(words * 0.85)} and {int(words * 1.2)} words "
        f"(the original is {words}). Cutting filler is good; padding to sound thorough is the "
        "failure mode — adding words without adding information lowers density and reads as "
        "generated."
    )
    return out


def _style_rules(content_type: str, project: int | str | None = None) -> list[str]:
    style = store.get_style(content_type, project)
    rules: list[str] = []
    for r in style.get("terminology", []):
        rules.append(f"Terminology — say '{r['value']}', not '{r['key']}'." + (f" {r['note']}" if r["note"] else ""))
    for r in style.get("tone", []):
        rules.append(f"Tone — {r['key']}: {r['value']}")
    for r in style.get("pillar", []):
        rules.append(f"Messaging pillar — {r['key']}: {r['value']}")
    for r in style.get("channel_rule", []):
        rules.append(f"Channel rule ({r['content_type'] or 'all'}) — {r['key']}: {r['value']}")
    return rules


def _section_findings(analysis: Analysis, contract: SectionContract) -> list[dict]:
    out = []
    for f in analysis.findings:
        overlapping = [
            e for e in f.evidence if e.start < contract.end and e.end > contract.start
        ]
        if not overlapping and f.evidence:
            continue
        out.append(
            {
                "severity": f.severity,
                "title": f.title,
                "why": f.explanation,
                "fix": f.fix,
                "spans": [e.text for e in overlapping[:12]],
            }
        )
    return out[:12]


def build(
    analysis: Analysis,
    *,
    strength: str = "standard",
    seo_keywords: list[str] | None = None,
    retrieve_k: int = 3,
    project: int | str | None = None,
) -> Brief:
    strength = strength.lower()
    if strength not in STRENGTH:
        strength = "standard"

    contracts = build_contracts(analysis.doc, seo_keywords=seo_keywords)
    kb = store.kb_stats(project)
    banned = sorted(
        set(store.banned_words(analysis.content_type, project)) | _flagged_words(analysis)
    )

    brief = Brief(
        strength=strength,
        content_type=analysis.content_type,
        risk=analysis.risk,
        global_constraints=_global_constraints(analysis),
        banned_words=banned,
        style_rules=_style_rules(analysis.content_type, project),
        kb_warning="" if kb["readiness"].startswith("READY") else kb["readiness"],
        project_name=kb.get("project_name", ""),
    )

    for c in contracts:
        query = f"{c.title}\n{' '.join(c.claims[:4])}"
        exemplars = store.retrieve_exemplars(query, analysis.content_type, retrieve_k, project)
        facts = store.retrieve_facts(query, retrieve_k + 2, project)
        brief.sections.append(
            {
                **c.to_dict(),
                "original_text": c.text,
                "findings_in_section": _section_findings(analysis, c),
                "voice_exemplars": exemplars,
                "available_facts": [f for f in facts if not f["stale"]],
                "stale_facts_not_to_use": [f for f in facts if f["stale"]],
            }
        )

    brief.instructions = render(brief)
    return brief


def _flagged_words(analysis: Analysis) -> set[str]:
    """AI-lexicon words actually present in this document, so the ban list is specific."""
    words: set[str] = set()
    for f in analysis.findings:
        if f.category != "lexicon":
            continue
        for e in f.evidence:
            token = e.text.lower().strip()
            if token in AI_WORDS:
                words.add(token)
    return words


def render(brief: Brief) -> str:
    """The markdown the agent actually follows."""
    lines: list[str] = []
    a = lines.append

    a("# Rewrite brief")
    a("")
    a(f"**Project:** {brief.project_name or 'default'}  |  **Content type:** {brief.content_type}  |  "
      f"**Strength:** {brief.strength}  |  **Risk before:** {brief.risk}/100")
    a("")
    a(f"**Mode:** {STRENGTH[brief.strength]}")
    a("")
    if brief.kb_warning:
        a(f"> **Knowledge base:** {brief.kb_warning}")
        a("")

    a("## Rules for the whole piece")
    a("")
    for c in brief.global_constraints:
        a(f"- {c}")
    a("")

    if brief.banned_words:
        a("### Banned words")
        a("")
        a("Do not use any of these, and do not substitute a different word from the same family:")
        a("")
        a(", ".join(f"`{w}`" for w in brief.banned_words))
        a("")

    if brief.style_rules:
        a("### House style")
        a("")
        for r in brief.style_rules:
            a(f"- {r}")
        a("")

    a("## Sections")
    a("")
    for s in brief.sections:
        a(f"### Section {s['section_index']}: {s['title']}")
        a("")
        a(f"*{s['word_count']} words in the original.*")
        a("")

        a("**Original:**")
        a("")
        a("```")
        a(s["original_text"].strip())
        a("```")
        a("")

        must = s["must_survive"]
        a("**Meaning contract — all of this must survive the rewrite:**")
        a("")
        if must["claims"]:
            a("Claims:")
            for c in must["claims"]:
                a(f"  - {c}")
        for label, key in (
            ("Entities (keep the names)", "entities"),
            ("Numbers (byte-identical)", "numbers_verbatim"),
            ("Quotes (byte-identical)", "quotes_verbatim"),
            ("URLs (byte-identical)", "urls_verbatim"),
            ("SEO keywords (must still appear)", "seo_keywords"),
        ):
            if must[key]:
                a(f"{label}: {', '.join(str(x) for x in must[key])}")
        a("")

        if s["findings_in_section"]:
            a("**What flags in this section, and what to do:**")
            a("")
            for f in s["findings_in_section"]:
                a(f"- **[{f['severity']}] {f['title']}**")
                if f["spans"]:
                    a(f"  - Spans: {'; '.join(repr(x) for x in f['spans'][:6])}")
                a(f"  - Fix: {f['fix']}")
            a("")

        if s["voice_exemplars"]:
            a("**Voice exemplars — match this rhythm and register, do not copy the content:**")
            a("")
            for ex in s["voice_exemplars"]:
                label = ex["title"] or f"exemplar #{ex['id']}"
                a(f"> *{label}* (similarity {ex['score']})")
                a("> ")
                for line in ex["text"].strip().splitlines():
                    a(f"> {line}")
                a("")
        else:
            a("**Voice exemplars:** none in the knowledge base for this content type. "
              "Write in a plain, direct register and flag that voice matching was unavailable.")
            a("")

        if s["available_facts"]:
            a("**Facts you may use to replace generic claims — cite the source in your change notes:**")
            a("")
            for f in s["available_facts"]:
                a(f"- {f['statement']}  _(source: {f['source']}, as of {f['as_of_date'] or 'undated'})_")
            a("")
        if s["stale_facts_not_to_use"]:
            a("**Stale facts — do NOT use these; they are out of date:**")
            a("")
            for f in s["stale_facts_not_to_use"]:
                a(f"- ~~{f['statement']}~~ _(as of {f['as_of_date'] or 'undated'})_")
            a("")

    a("## When you are done")
    a("")
    a("1. Return the full rewritten document as markdown — every section, in order.")
    a("2. Then call `verify_rewrite` with the original and your rewrite. It re-runs the analyzer, "
      "checks meaning preservation, and confirms numbers, quotes, and URLs survived.")
    a("3. If `verify_rewrite` returns `passed: false`, fix only the sections it names and verify "
      "again. Stop after three attempts and report what is still flagged — do not keep grinding, "
      "since quality degrades faster than the score improves.")
    return "\n".join(lines)
