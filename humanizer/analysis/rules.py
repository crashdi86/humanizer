"""Layer 6.1 + 6.2: rule and statistic findings.

Instant, free, and fully explainable — every finding here can be pointed at a
span and justified without invoking a model.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from humanizer.analysis.baselines import BaselineSet
from humanizer.analysis.findings import Evidence, Finding, severity_for
from humanizer.analysis.lexicon import AI_WORDS, CONSTRUCTIONS, SUSPICIOUS_CHARS
from humanizer.analysis.stats import Metrics, summary_sentences, uniform_run
from humanizer.text import Document, normalize_for_match

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")

# Below these, per-1k rates and variances are dominated by sampling noise rather than
# style. Short inputs (a meta description, a headline) still get lexicon, construction,
# repetition, and predictability findings — those work fine on a single sentence.
MIN_RATE_WORDS = 80
MIN_PARAGRAPHS = 3


def scan_lexicon(doc: Document) -> tuple[list[Evidence], Counter, int]:
    """Locate AI-typical vocabulary. Returns evidence, per-word counts, raw hit count."""
    evidence: list[Evidence] = []
    counts: Counter = Counter()
    for m in _TOKEN_RE.finditer(doc.text):
        token = m.group(0).lower().replace("’", "'")
        weight = AI_WORDS.get(token)
        if not weight:
            continue
        counts[token] += 1
        evidence.append(
            Evidence(
                start=m.start(),
                end=m.end(),
                text=m.group(0),
                note=f"weight {weight}",
            )
        )
    return evidence, counts, len(evidence)


def scan_constructions(doc: Document) -> tuple[list[tuple[str, int, str, str, Evidence]], int]:
    """Locate multi-word AI constructions. Overlapping matches are kept once per span."""
    hits: list[tuple[str, int, str, str, Evidence]] = []
    seen: set[tuple[int, int]] = set()
    for pattern, label, weight, why, fix in CONSTRUCTIONS:
        for m in pattern.finditer(doc.text):
            key = (m.start(), m.end())
            if key in seen:
                continue
            seen.add(key)
            hits.append(
                (label, weight, why, fix, Evidence(m.start(), m.end(), m.group(0).strip()))
            )
    return hits, len(hits)


def _metric_finding(
    *,
    metric: str,
    baselines: BaselineSet,
    value: float,
    category: str,
    title: str,
    explanation: str,
    fix: str,
    evidence: list[Evidence] | None = None,
    min_ratio: float = 1.4,
    enough_data: bool = True,
) -> Finding | None:
    # Rates and variances need a reasonable sample. On a 30-word meta description a single
    # em-dash swings the per-1k rate by a factor of two, and one paragraph has no length
    # variance at all — reporting either as a finding is noise dressed up as measurement.
    if not enough_data:
        return None
    base = baselines.get(metric)
    if base is None:
        return None
    ratio = base.ratio(value)
    if ratio < min_ratio:
        return None
    calib = "your own exemplars" if base.source == "kb" else "shipped default (KB not calibrated)"
    return Finding(
        category=category,
        severity=severity_for(ratio),
        title=title,
        explanation=(
            f"{explanation} Measured {value:.2f} against a human baseline of "
            f"{base.mean:.2f} (±{base.std:.2f}) for {baselines.content_type} — "
            f"{ratio:.1f}× the expected level. Baseline source: {calib}."
        ),
        fix=fix,
        evidence=evidence or [],
        metric=round(value, 4),
        baseline=round(base.mean, 4),
        layer="stats",
    )


def analyze(doc: Document, metrics: Metrics, baselines: BaselineSet) -> list[Finding]:
    findings: list[Finding] = []
    text = doc.text

    # --- hygiene: previously-humanized markers -----------------------------
    hygiene: list[Evidence] = []
    for ch, name in SUSPICIOUS_CHARS.items():
        idx = text.find(ch)
        while idx >= 0:
            hygiene.append(Evidence(idx, idx + len(ch), repr(ch), name))
            idx = text.find(ch, idx + 1)
    if hygiene:
        findings.append(
            Finding(
                category="hygiene",
                severity="critical",
                title=f"{len(hygiene)} invisible or homoglyph character(s) in the source",
                explanation=(
                    "Zero-width characters and Cyrillic look-alikes are the signature of a "
                    "commercial 'humanizer' having already processed this text. Detectors "
                    "normalize Unicode before scoring, so these buy nothing — but they do "
                    "mark the text as tampered with, and they survive copy-paste into a CMS."
                ),
                fix="Strip these characters before doing anything else. Treat the text as previously machine-processed.",
                evidence=hygiene[:50],
                metric=float(len(hygiene)),
                layer="rules",
            )
        )

    # --- lexicon -----------------------------------------------------------
    lex_evidence, lex_counts, _ = scan_lexicon(doc)
    if lex_counts:
        heavy = sorted(
            lex_counts.items(), key=lambda kv: (-AI_WORDS.get(kv[0], 0) * kv[1], -kv[1])
        )
        top = ", ".join(f"'{w}' ×{c}" for w, c in heavy[:8])
        f = _metric_finding(
            metric="ai_words_per_1k",
            baselines=baselines,
            value=metrics.ai_words_per_1k,
            category="lexicon",
            title=f"AI-typical vocabulary: {top}",
            explanation=(
                "These are words whose frequency measurably jumped in text written after "
                "LLMs became widespread (Kobak et al. found 454 such excess words). "
                "Stylometric detectors and Copyleaks' 'AI Phrases' check score them directly."
            ),
            fix=(
                "Replace each with the word you'd use out loud. Most have a plain synonym "
                "('delve into' → 'dig into' or just 'examine'; 'leverage' → 'use'). "
                "Do not swap one flagged word for another flagged word."
            ),
            evidence=lex_evidence[:80],
            enough_data=metrics.word_count >= MIN_RATE_WORDS,
        )
        if f:
            findings.append(f)
        # A single word repeated many times is its own tell, independent of rate.
        for word, count in lex_counts.items():
            if count >= 4 and AI_WORDS.get(word, 0) >= 2:
                spans = [e for e in lex_evidence if e.text.lower() == word]
                findings.append(
                    Finding(
                        category="lexicon",
                        severity="high",
                        title=f"'{word}' used {count} times",
                        explanation=(
                            f"Repeating a high-signal AI word {count} times in one piece is a "
                            "stronger tell than the overall rate. Human writers vary; models settle "
                            "into a favourite and reuse it."
                        ),
                        fix=f"Keep at most one '{word}'. Rewrite the rest with different, concrete verbs.",
                        evidence=spans[:20],
                        metric=float(count),
                        layer="rules",
                    )
                )

    # --- constructions -----------------------------------------------------
    hits, _ = scan_constructions(doc)
    grouped: dict[str, list] = defaultdict(list)
    meta: dict[str, tuple[int, str, str]] = {}
    for label, weight, why, fix, ev in hits:
        grouped[label].append(ev)
        meta[label] = (weight, why, fix)
    for label, evs in sorted(grouped.items(), key=lambda kv: -meta[kv[0]][0] * len(kv[1])):
        weight, why, fix = meta[label]
        severity = {3: "critical", 2: "high", 1: "medium"}[weight]
        if len(evs) == 1 and weight == 1:
            severity = "low"
        findings.append(
            Finding(
                category="construction",
                severity=severity,
                title=f"{label} — {len(evs)} occurrence{'s' if len(evs) > 1 else ''}",
                explanation=why,
                fix=fix,
                evidence=evs[:20],
                metric=float(len(evs)),
                layer="rules",
            )
        )

    # --- punctuation & formatting -----------------------------------------
    dash_ev = [Evidence(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[—–]", text)]
    f = _metric_finding(
        metric="em_dash_per_1k",
        baselines=baselines,
        value=metrics.em_dash_per_1k,
        category="punctuation",
        title=f"Em-dash density: {len(dash_ev)} in {metrics.word_count} words",
        enough_data=metrics.word_count >= MIN_RATE_WORDS,
        explanation=(
            "Heavy em-dash use is one of the most widely-recognized surface tells of "
            "chat-model prose, and it is trivially countable by both classifiers and humans."
        ),
        fix=(
            "Convert most to full stops, commas, or parentheses. Vary the repair — replacing "
            "every dash with the same construction creates a new uniformity signal."
        ),
        evidence=dash_ev[:40],
    )
    if f:
        findings.append(f)

    if metrics.curly_quote_count and '"' not in text:
        findings.append(
            Finding(
                category="punctuation",
                severity="medium",
                title=f"All {metrics.curly_quote_count} quotes are typographic, none straight",
                explanation=(
                    "Uniformly curly quotes with no straight quotes anywhere is a paste artifact "
                    "from a chat UI. Human drafts written in an editor are usually mixed."
                ),
                fix="Normalize quotes to whatever your CMS actually produces.",
                metric=float(metrics.curly_quote_count),
                layer="rules",
            )
        )

    for metric, category, title, why, fix in (
        (
            "bold_per_1k",
            "punctuation",
            "Bold-phrase density above human baseline",
            "Models bold key phrases far more than human writers do; reviewers read heavy "
            "mid-paragraph bolding as machine formatting.",
            "Keep bold for genuine UI labels and true headings. Delete emphasis bolding.",
        ),
        (
            "bullet_ratio",
            "structure",
            "Bullet-heavy structure",
            "Converting prose into parallel bullets is a default LLM move and a structural "
            "tell that both classifiers and editors pick up.",
            "Turn at least half the bullets back into connected prose with real transitions.",
        ),
        (
            "transition_per_1k",
            "structure",
            "Discourse-marker density above baseline",
            "'Moreover / furthermore / additionally' at this rate signals machine-assembled "
            "argument scaffolding rather than a writer thinking through a point.",
            "Delete most connectives. If the logic doesn't survive, the ordering was wrong, not the connective.",
        ),
    ):
        value = getattr(metrics, metric)
        f = _metric_finding(
            enough_data=metrics.word_count >= MIN_RATE_WORDS,
            metric=metric,
            baselines=baselines,
            value=value,
            category=category,
            title=title,
            explanation=why,
            fix=fix,
        )
        if f:
            findings.append(f)

    # --- burstiness --------------------------------------------------------
    if metrics.sentence_count >= 6:
        f = _metric_finding(
            enough_data=metrics.word_count >= MIN_RATE_WORDS,
            metric="sentence_len_std",
            baselines=baselines,
            value=metrics.sentence_len_std,
            category="burstiness",
            title=(
                f"Low burstiness: sentence lengths cluster at "
                f"{metrics.mean_sentence_len:.0f}±{metrics.sentence_len_std:.1f} words"
            ),
            explanation=(
                "Burstiness — variance in sentence length and complexity — is the single most "
                "used explainer metric across the detector industry. Human writing swings between "
                "very short and very long sentences; models regress to a comfortable middle."
            ),
            fix=(
                f"Target a range of 4–38 words. Current spread is "
                f"{metrics.sentence_len_min}–{metrics.sentence_len_max}. Break the longest "
                "sentences in two and merge short adjacent ones, then add at least one "
                "deliberate fragment or one-clause sentence per section."
            ),
        )
        if f:
            findings.append(f)

        for run in uniform_run(doc.sentences):
            findings.append(
                Finding(
                    category="burstiness",
                    severity="high",
                    title=f"{len(run)} consecutive sentences of near-identical length",
                    explanation=(
                        f"Sentences {run[0].index + 1}–{run[-1].index + 1} all land within a "
                        "3-word band. A whole-document variance score can look acceptable while a "
                        "passage like this is metronomic — this is what a reader hears as 'AI'."
                    ),
                    fix="Rewrite this passage with deliberately mixed lengths; at least one sentence under 8 words.",
                    evidence=[Evidence(s.start, s.end, s.text, f"{s.word_count} words") for s in run],
                    metric=float(len(run)),
                    layer="stats",
                )
            )

    # --- structural uniformity --------------------------------------------
    prose_paras = sum(1 for p in doc.paragraphs if not p.is_heading and not p.is_bullet and p.word_count > 0)
    f = _metric_finding(
        enough_data=prose_paras >= MIN_PARAGRAPHS and metrics.word_count >= MIN_RATE_WORDS,
        metric="para_len_cv",
        baselines=baselines,
        value=metrics.para_len_cv,
        category="structure",
        title="Paragraphs are unusually uniform in length",
        explanation=(
            "Models draft paragraphs of eerily equal size because they plan by slot rather than "
            "by argument. Human paragraphs vary with what each one has to do."
        ),
        fix="Let one paragraph be a single sentence and another run long. Length should follow the point being made.",
    )
    if f:
        findings.append(f)

    if metrics.section_count >= 3 and 0 < metrics.section_len_cv < 0.25:
        findings.append(
            Finding(
                category="structure",
                severity="medium",
                title=f"All {metrics.section_count} sections are near-identical in length",
                explanation=(
                    "Section symmetry this tight (variation under 25%) almost never happens when a "
                    "human writes to the shape of the material; it happens when a model fills an outline."
                ),
                fix="Let the section with the most to say be visibly longer, and cut or merge the thinnest one.",
                metric=round(metrics.section_len_cv, 3),
                layer="stats",
            )
        )

    summaries = summary_sentences(doc)
    if summaries:
        findings.append(
            Finding(
                category="structure",
                # One closing summary is a stylistic choice; a pattern of them is a tell.
                severity="high" if len(summaries) >= 2 else "medium",
                title=f"{len(summaries)} section(s) end with a restatement sentence",
                explanation=(
                    "Closing each section by summarizing what it just said is a hallmark of "
                    "generated structure. It carries no new information, and human reviewers "
                    "flag it faster than any classifier does."
                ),
                fix="Delete these sentences outright. If a section needs a landing, end it on the most specific detail instead.",
                evidence=[Evidence(s.start, s.end, s.text) for s in summaries],
                metric=float(len(summaries)),
                layer="stats",
            )
        )

    # --- repetition --------------------------------------------------------
    if metrics.sentence_count >= 8:
        top_word, top_count = (metrics.opener_counts.most_common(1) or [("", 0)])[0]
        share = top_count / max(metrics.sentence_count, 1)
        if share >= 0.20 and top_count >= 3:
            spans = [
                Evidence(s.start, s.end, s.text[:60])
                for s in doc.sentences
                if s.words and s.words[0].lower() == top_word
            ]
            findings.append(
                Finding(
                    category="repetition",
                    severity="high" if share >= 0.3 else "medium",
                    title=f"{top_count} of {metrics.sentence_count} sentences open with '{top_word.title()}'",
                    explanation=(
                        f"{share:.0%} of sentences share one opening word. Opener diversity is a "
                        "standard repetition feature in detector stacks and is immediately audible when read aloud."
                    ),
                    fix="Recast these openings: lead with the actor, a time, a number, or a subordinate clause.",
                    evidence=spans[:20],
                    metric=round(share, 3),
                    layer="stats",
                )
            )

        f = _metric_finding(
            metric="common_opener_ratio",
            baselines=baselines,
            value=metrics.common_opener_ratio,
            category="repetition",
            title="Sentence openers cluster on generic determiners",
            explanation=(
                "A high share of sentences beginning with The/This/It/There indicates the text "
                "keeps pointing back at abstractions instead of introducing new actors."
            ),
            fix="Rewrite so more sentences begin with a concrete subject — a person, product, number, or date.",
        )
        if f:
            findings.append(f)

    if metrics.repeated_trigrams:
        notable = [(g, c) for g, c in metrics.repeated_trigrams if c >= 3 and len(g.split()) == 3]
        notable = [
            (g, c) for g, c in notable
            if not all(w in {"the", "a", "an", "of", "to", "in", "and", "is", "it", "for", "on", "that"} for w in g.split())
        ]
        if notable:
            evs: list[Evidence] = []
            norm = normalize_for_match(text)
            for phrase, _ in notable[:5]:
                for m in re.finditer(re.escape(phrase), norm):
                    evs.append(Evidence(m.start(), m.end(), text[m.start():m.end()]))
            findings.append(
                Finding(
                    category="repetition",
                    severity="medium",
                    title="Repeated three-word phrases: " + ", ".join(f"'{g}' ×{c}" for g, c in notable[:5]),
                    explanation=(
                        "Verbatim n-gram reuse across a short piece is a direct repetition signal. "
                        "Models loop phrasing when they lack new material to add."
                    ),
                    fix="Say each of these once. Where the idea genuinely recurs, advance it instead of restating it.",
                    evidence=evs[:20],
                    metric=round(metrics.trigram_repeat_ratio, 4),
                    layer="stats",
                )
            )

    findings.sort(key=lambda f: f.rank, reverse=True)
    return findings
