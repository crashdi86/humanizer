"""The unit of output for every analysis layer.

A finding is only useful if it can be pointed at. Every finding therefore carries
character spans into the original text, a plain-English reason detectors care,
and a fix that can be pasted into a rewrite instruction verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from humanizer.config import SEVERITY_RANK

CATEGORIES = (
    "lexicon",        # AI-typical vocabulary
    "construction",   # phrase-level patterns
    "punctuation",    # em-dashes, curly quotes, bolding
    "structure",      # uniform paragraphs, formulaic openers/closers
    "burstiness",     # sentence-length variance
    "repetition",     # n-gram and opener reuse
    "specificity",    # generic, unfalsifiable claims
    "hygiene",        # zero-width chars, homoglyphs
    "perplexity",     # local oracle
)


@dataclass
class Evidence:
    start: int
    end: int
    text: str
    note: str = ""

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "text": self.text, "note": self.note}


@dataclass
class Finding:
    category: str
    severity: str            # low | medium | high | critical
    title: str
    explanation: str         # why a detector reacts to this
    fix: str                 # what to do instead — becomes a rewrite constraint
    evidence: list[Evidence] = field(default_factory=list)
    metric: float | None = None
    baseline: float | None = None
    layer: str = "rules"

    @property
    def rank(self) -> tuple[int, int]:
        return (SEVERITY_RANK.get(self.severity, 0), len(self.evidence))

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "severity": self.severity,
            "title": self.title,
            "explanation": self.explanation,
            "fix": self.fix,
            "metric": self.metric,
            "baseline": self.baseline,
            "layer": self.layer,
            "evidence": [e.to_dict() for e in self.evidence],
            "evidence_count": len(self.evidence),
        }


def severity_for(ratio: float) -> str:
    """Map an observed/baseline ratio onto a severity band."""
    if ratio >= 3.0:
        return "critical"
    if ratio >= 2.0:
        return "high"
    if ratio >= 1.4:
        return "medium"
    return "low"
