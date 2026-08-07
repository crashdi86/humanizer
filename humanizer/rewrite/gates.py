"""Step 5: quality gates. Nothing passes on the detection score alone.

The failure mode these exist to catch is the one every commercial humanizer has:
a rewrite that scores beautifully and has quietly dropped a statistic, changed a
claim, invented a number, or flattened the prose to elementary-school reading level.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from humanizer.kb import embed, store
from humanizer.text import parse, preserved_tokens, words

_VOWELS = "aeiouy"


@dataclass
class Gate:
    name: str
    passed: bool
    detail: str
    severity: str = "high"     # how much a failure matters
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "gate": self.name,
            "passed": self.passed,
            "severity": self.severity,
            "detail": self.detail,
            **({"data": self.data} if self.data else {}),
        }


def _syllables(word: str) -> int:
    w = word.lower().strip("'’-")
    if not w:
        return 0
    count, prev_vowel = 0, False
    for ch in w:
        is_vowel = ch in _VOWELS
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if w.endswith("e") and count > 1 and not w.endswith(("le", "ee")):
        count -= 1
    return max(count, 1)


def readability(text: str) -> dict:
    doc = parse(text)
    sentences = [s for s in doc.sentences if s.word_count > 0]
    tokens = words(text)
    if not sentences or not tokens:
        return {"flesch": 0.0, "grade": 0.0, "words_per_sentence": 0.0}
    wps = len(tokens) / len(sentences)
    spw = sum(_syllables(w) for w in tokens) / len(tokens)
    return {
        "flesch": round(206.835 - 1.015 * wps - 84.6 * spw, 1),
        "grade": round(0.39 * wps + 11.8 * spw - 15.59, 1),
        "words_per_sentence": round(wps, 1),
    }


def _normalize_number(n: str) -> str:
    return re.sub(r"[,\s]", "", n).rstrip(".").lower()


# How much surface change each strength is allowed before drift is suspected. A deep
# rework is *supposed* to move the wording — holding it to the same similarity floor as
# a light touch would make the gate fire every time and train people to ignore it.
STRENGTH_TOLERANCE = {"light": 0.06, "standard": -0.04, "deep": -0.12}


def check(
    original: str,
    rewrite: str,
    content_type: str = "generic",
    strength: str = "standard",
    project: int | str | None = None,
) -> tuple[list[Gate], dict]:
    gates: list[Gate] = []
    tolerance = STRENGTH_TOLERANCE.get(strength.lower(), STRENGTH_TOLERANCE["standard"])

    # --- meaning preservation ---------------------------------------------
    sim = embed.similarity(original, rewrite)
    threshold = round(embed.similarity_threshold() + tolerance, 3)
    gates.append(
        Gate(
            name="meaning_preservation",
            passed=sim >= threshold,
            # Advisory, not blocking: low surface similarity on a deep rework is expected.
            # contract_coverage is what actually decides whether meaning was lost.
            severity="medium",
            detail=(
                f"Document-level similarity {sim:.3f} against a floor of {threshold:.2f} "
                f"for '{strength}' strength, using {embed.backend_note()}."
                + (
                    ""
                    if sim >= threshold
                    else " The rewrite may have drifted from the original's meaning — check the "
                    "contract_coverage gate below to see which specific claims went missing."
                )
            ),
            data={
                "similarity": round(sim, 4),
                "threshold": threshold,
                "strength": strength,
                "backend": embed.backend(),
            },
        )
    )

    # --- meaning contract coverage ----------------------------------------
    # Surface similarity says a rewrite moved; it does not say what it lost. This finds
    # the specific claims with no close counterpart in the rewrite, which is the check
    # that actually matters when structure is allowed to change.
    from humanizer.rewrite.contract import build as build_contracts

    orig_parsed = parse(original)
    claims = [c for sc in build_contracts(orig_parsed) for c in sc.claims]
    dropped: list[dict] = []
    floor = embed.contract_floor()
    if claims:
        sentences = [s.text for s in parse(rewrite).sentences if s.word_count >= 4]
        if sentences:
            # Also match against adjacent sentence pairs: a rewrite may legitimately split
            # one claim across two sentences, and neither alone would match.
            windows = sentences + [
                f"{a} {b}" for a, b in zip(sentences, sentences[1:])
            ]
            best = embed.encode(claims) @ embed.encode(windows).T
            for i, claim in enumerate(claims):
                score = float(best[i].max())
                if score < floor:
                    dropped.append({"claim": claim[:160], "best_match": round(score, 3)})
        else:
            # No usable sentences in the rewrite means nothing can cover the claims.
            dropped = [{"claim": c[:160], "best_match": 0.0} for c in claims]
    allowed = max(1, round(len(claims) * 0.15))
    gates.append(
        Gate(
            name="contract_coverage",
            passed=len(dropped) <= allowed,
            severity="critical",
            detail=(
                f"All {len(claims)} claims from the original have a counterpart in the rewrite."
                if not dropped
                else f"{len(dropped)} of {len(claims)} claims have no counterpart in the rewrite: "
                + "; ".join(d["claim"][:90] for d in dropped[:4])
                + ". This check uses static embeddings and is coarse — read the listed claims and "
                "confirm they are genuinely gone before rewriting."
            ),
            data={"dropped_claims": dropped, "total_claims": len(claims), "floor": floor if claims else None},
        )
    )

    # Per-section, so drift can be localized rather than just detected.
    orig_doc, new_doc = parse(original), parse(rewrite)
    weak_sections = []
    if len(orig_doc.sections) == len(new_doc.sections) and len(orig_doc.sections) > 1:
        for a, b in zip(orig_doc.sections, new_doc.sections):
            a_text = original[a.start:a.end]
            b_text = rewrite[b.start:b.end]
            if not a_text.strip() or not b_text.strip():
                continue
            s = embed.similarity(a_text, b_text)
            if s < threshold - 0.05:
                weak_sections.append({"section": a.index, "title": a.title, "similarity": round(s, 3)})
        gates.append(
            Gate(
                name="section_meaning_preservation",
                passed=not weak_sections,
                severity="medium",
                detail=(
                    "Every section stayed close to its original."
                    if not weak_sections
                    else f"{len(weak_sections)} section(s) drifted: "
                    + ", ".join(f"§{w['section']} '{w['title']}' ({w['similarity']})" for w in weak_sections)
                ),
                data={"weak_sections": weak_sections},
            )
        )

    # --- verbatim preservation --------------------------------------------
    o_tokens, n_tokens = preserved_tokens(original), preserved_tokens(rewrite)
    missing: dict[str, list[str]] = {}

    orig_numbers = {_normalize_number(x) for x in o_tokens["numbers"] if _normalize_number(x)}
    new_numbers = {_normalize_number(x) for x in n_tokens["numbers"] if _normalize_number(x)}
    dropped_numbers = sorted(orig_numbers - new_numbers)
    if dropped_numbers:
        missing["numbers"] = dropped_numbers

    for key in ("urls", "emails"):
        dropped = sorted(set(o_tokens[key]) - set(n_tokens[key]))
        if dropped:
            missing[key] = dropped

    dropped_quotes = [q for q in o_tokens["quotes"] if q not in rewrite]
    if dropped_quotes:
        missing["quotes"] = dropped_quotes[:5]

    gates.append(
        Gate(
            name="verbatim_preservation",
            passed=not missing,
            severity="critical",
            detail=(
                "All numbers, URLs, emails, and quotes survived."
                if not missing
                else "Dropped or altered: "
                + "; ".join(f"{k} → {', '.join(str(x)[:60] for x in v[:6])}" for k, v in missing.items())
            ),
            data={"missing": missing},
        )
    )

    # --- fabrication check -------------------------------------------------
    invented = [n for n in sorted(new_numbers - orig_numbers) if re.search(r"\d{2,}|%|\$", n)]
    backed, unbacked, stray_years = [], [], []
    if invented:
        # A fact's source and date are part of what the brief hands the writer, so citing
        # "the March 2026 retention review" is correct sourcing, not invention. Matching
        # only against statement text flagged the tool's own instructions as fabrication.
        facts_text = " ".join(
            f"{f['statement']} {f['source']} {f['as_of_date'] or ''}"
            for f in store.all_facts(project)
        ).lower()
        haystack = re.sub(r"[,\s-]", "", facts_text)
        for n in invented:
            if _normalize_number(n) in haystack:
                backed.append(n)
            elif re.fullmatch(r"(19|20)\d{2}", _normalize_number(n)):
                # A bare year is a much weaker signal than an invented statistic. Worth
                # surfacing, not worth blocking on — otherwise the gate cries wolf and
                # gets ignored on the occasions it catches a real fabricated number.
                stray_years.append(n)
            else:
                unbacked.append(n)

    detail = "No unsourced specifics introduced."
    if unbacked:
        detail = (
            f"{len(unbacked)} number(s) appear in the rewrite but in neither the original nor the "
            f"knowledge base: {', '.join(unbacked[:8])}. Every new specific must trace to a KB fact — "
            "fabricated statistics are exactly how humanizers get caught."
        )
    elif stray_years:
        detail = (
            f"No invented statistics. New year reference(s) not found in the original or knowledge "
            f"base: {', '.join(stray_years)} — check they are accurate."
        )
    gates.append(
        Gate(
            name="fact_integrity",
            passed=not unbacked,
            severity="critical",
            detail=detail,
            data={"unbacked": unbacked, "backed_by_kb": backed, "stray_years": stray_years},
        )
    )

    # --- banned words ------------------------------------------------------
    banned = store.banned_words(content_type, project)
    if banned:
        lowered = rewrite.lower()
        hits = [w for w in banned if re.search(rf"\b{re.escape(w.lower())}\b", lowered)]
        gates.append(
            Gate(
                name="banned_words",
                passed=not hits,
                severity="medium",
                detail=("No banned terms." if not hits else f"Banned terms present: {', '.join(hits)}"),
                data={"hits": hits},
            )
        )

    # --- readability -------------------------------------------------------
    # Calibration note: measured on reference texts, human business writing lands at
    # reading grade 6.4–7.2 and good rewrites at 7.7–8.0, while AI-drafted corporate prose
    # sits at 12.6–13.2 because of nominalizations and long clauses. So a *drop* in grade
    # is the normal, desirable outcome of a good rewrite — gating on it punishes success.
    # Genuine degeneracy looks different: grade near 4 with telegraphic sentences (the
    # reference degraded sample scored grade 3.8 at 4.3 words per sentence).
    r_before, r_after = readability(original), readability(rewrite)
    grade_drop = r_before["grade"] - r_after["grade"]
    degraded = (r_after["grade"] < 5.5 and grade_drop > 3.0) or r_after["words_per_sentence"] < 7.0
    gates.append(
        Gate(
            name="readability",
            passed=not degraded,
            severity="high",
            detail=(
                f"Reading grade {r_before['grade']} → {r_after['grade']}, "
                f"Flesch {r_before['flesch']} → {r_after['flesch']}, "
                f"{r_before['words_per_sentence']} → {r_after['words_per_sentence']} words per sentence."
                + (
                    " That is the classic humanizer failure — prose chopped into elementary-school "
                    "register to lower predictability."
                    if degraded
                    else " A lower grade than the original is expected and fine; AI drafts inflate "
                    "reading level with nominalizations."
                )
            ),
            data={"before": r_before, "after": r_after},
        )
    )

    # --- length ------------------------------------------------------------
    o_words, n_words = len(words(original)), len(words(rewrite))
    ratio = n_words / max(o_words, 1)
    gates.append(
        Gate(
            name="length",
            passed=0.70 <= ratio <= 1.45,
            severity="medium",
            detail=f"{o_words} → {n_words} words ({ratio:.0%} of original).",
            data={"before": o_words, "after": n_words, "ratio": round(ratio, 3)},
        )
    )

    summary = {
        "passed": all(g.passed for g in gates if g.severity in ("critical", "high")),
        "critical_failures": [g.name for g in gates if not g.passed and g.severity == "critical"],
        "warnings": [g.name for g in gates if not g.passed and g.severity in ("high", "medium")],
        "readability": {"before": r_before, "after": r_after},
    }
    return gates, summary
