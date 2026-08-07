"""Orchestrates the analysis layers and produces a single report object."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

from humanizer import ENGINE_VERSION
from humanizer.analysis import oracle as oracle_mod
from humanizer.analysis import rules, stats
from humanizer.analysis.baselines import BaselineSet
from humanizer.analysis.findings import Finding
from humanizer.config import SEVERITY_RANK
from humanizer.text import Document, parse

SEVERITY_POINTS = {"critical": 18, "high": 10, "medium": 5, "low": 2}


@dataclass
class Analysis:
    text: str
    text_hash: str
    content_type: str
    doc: Document
    metrics: stats.Metrics
    findings: list[Finding]
    oracle: oracle_mod.OracleResult
    baselines: BaselineSet
    risk: int = 0
    engine_version: str = ENGINE_VERSION
    sentence_heat: dict[int, float] = field(default_factory=dict)

    def to_dict(self, include_evidence: bool = True) -> dict:
        return {
            "engine_version": self.engine_version,
            "text_hash": self.text_hash,
            "content_type": self.content_type,
            "risk": self.risk,
            "risk_band": risk_band(self.risk),
            "word_count": self.metrics.word_count,
            "sentence_count": self.metrics.sentence_count,
            "baseline_calibrated": self.baselines.is_calibrated,
            "metrics": self.metrics.to_dict(),
            "oracle": self.oracle.to_dict(),
            "findings": [
                (f.to_dict() if include_evidence else {**f.to_dict(), "evidence": []})
                for f in self.findings
            ],
            "counts_by_severity": self.severity_counts(),
        }

    def severity_counts(self) -> dict[str, int]:
        out = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for f in self.findings:
            out[f.severity] = out.get(f.severity, 0) + 1
        return out


def risk_band(risk: int) -> str:
    if risk >= 70:
        return "high — reads as machine-generated and would likely flag"
    if risk >= 40:
        return "moderate — several strong tells, would flag on strict detectors"
    if risk >= 20:
        return "low — a few surface tells, mostly cosmetic"
    return "minimal — no strong signals found"


# Raw evidence points are unbounded — a bad 3,000-word piece can accumulate several
# hundred. Squashing them through 1-exp(-raw/SCALE) keeps the top of the range usable
# instead of pinning every flawed document at 100. SCALE is set so a document with
# roughly a dozen strong findings lands in the low 90s.
SCALE = 115.0


def _score(findings: list[Finding], oracle: oracle_mod.OracleResult, word_count: int) -> int:
    """Composite 0–100 risk. Density-aware so long docs aren't punished for length."""
    raw = 0.0
    for f in findings:
        pts = SEVERITY_POINTS.get(f.severity, 2)
        # Repeated evidence of the same finding adds sub-linearly.
        multiplier = 1.0 + min(len(f.evidence), 25) ** 0.5 / 5.0
        raw += pts * multiplier

    # Normalize toward a 1,000-word reference length.
    if word_count > 0:
        raw *= (1000.0 / max(word_count, 250)) ** 0.35

    if oracle.available:
        # Ratio below ~1.0 pushes risk up steeply; above 1.05 pulls it down.
        raw += max(0.0, (1.00 - oracle.ratio)) * 120.0
        raw -= max(0.0, (oracle.ratio - 1.05)) * 60.0

    raw = max(raw, 0.0)
    return max(0, min(100, round(100.0 * (1.0 - math.exp(-raw / SCALE)))))


def _heat(analysis_findings: list[Finding], doc: Document, oracle: oracle_mod.OracleResult) -> dict[int, float]:
    """Per-sentence 0–1 heat for the report heatmap."""
    heat: dict[int, float] = {s.index: 0.0 for s in doc.sentences}
    bounds = [(s.index, s.start, s.end) for s in doc.sentences]

    for f in analysis_findings:
        pts = SEVERITY_POINTS.get(f.severity, 2) / 18.0
        for ev in f.evidence:
            for idx, start, end in bounds:
                if ev.start < end and ev.end > start:
                    heat[idx] = min(1.0, heat[idx] + pts * 0.6)

    for s in oracle.sentences:
        if s.ratio < 0.90:
            heat[s.index] = min(1.0, heat.get(s.index, 0.0) + (0.90 - s.ratio) * 1.5)

    return heat


def _oracle_calibration(overrides: dict | None) -> tuple | None:
    """Pull KB-measured oracle stats out of the baseline overrides, if they exist."""
    if not overrides:
        return None
    nll, ratio = overrides.get("oracle_nll"), overrides.get("oracle_ratio")
    if not nll or not ratio:
        return None
    # (mean, std) each; guard against a degenerate std from near-identical samples.
    return ((nll[0], max(nll[1], 0.25)), (ratio[0], max(ratio[1], 0.05)))


def analyze(
    text: str,
    content_type: str = "generic",
    *,
    baseline_overrides: dict | None = None,
    use_oracle: bool = True,
) -> Analysis:
    doc = parse(text)
    baselines = BaselineSet(content_type, baseline_overrides)

    _, _, lex_hits = rules.scan_lexicon(doc)
    _, con_hits = rules.scan_constructions(doc)
    metrics = stats.compute(doc, lex_hits, con_hits)

    findings = rules.analyze(doc, metrics, baselines)

    oracle_result = (
        oracle_mod.score(text, doc.sentences)
        if use_oracle
        else oracle_mod.OracleResult(available=False, reason="oracle disabled for this run")
    )
    calibration = _oracle_calibration(baseline_overrides)
    oracle_result.calibration = calibration
    findings.extend(oracle_mod.findings_from(oracle_result, calibration))
    findings.sort(key=lambda f: (SEVERITY_RANK.get(f.severity, 0), len(f.evidence)), reverse=True)

    analysis = Analysis(
        text=text,
        text_hash=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        content_type=content_type,
        doc=doc,
        metrics=metrics,
        findings=findings,
        oracle=oracle_result,
        baselines=baselines,
    )
    analysis.risk = _score(findings, oracle_result, metrics.word_count)
    analysis.sentence_heat = _heat(findings, doc, oracle_result)
    return analysis
