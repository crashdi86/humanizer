"""Layer 6.2b: local perplexity / curvature oracle (MLX, Apple Silicon).

This is the loop oracle. The spec deferred it to Phase 2 because it assumed
paid detector APIs were available for ground truth; running fully local makes it
load-bearing, so it ships in v1.

What it computes, per token, from one small local LM:

    nll  = -log p(token | prefix)        how surprised the model was
    ent  = H(p(· | prefix))              how uncertain it expected to be

Human text has high nll relative to ent — a person writes things the model would
not have chosen even when the model was confident. Machine text sits close to the
model's own expectation, so nll/ent trends toward 1.0 or below. This ratio is a
single-model approximation of Binoculars (arXiv:2401.12070), which uses two
models; set HUMANIZER_ORACLE_OBSERVER to a second model of the same family to
get the real two-model score.

Honest limitation: this correlates with commercial classifiers, it is not one.
It is a fast, free, deterministic gradient to optimize against inside the rewrite
loop — which is exactly the role the spec assigns it. Do not report its output as
"a detector score".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from humanizer.config import ORACLE_MODEL, ORACLE_OBSERVER

_STATE: dict[str, object] = {}

# Window size in tokens. Small models degrade on very long contexts and we only
# need local predictability, so a sliding window is both faster and more stable.
WINDOW = 512
STRIDE = 448  # overlap keeps every scored token conditioned on real context


@dataclass
class SentenceScore:
    index: int
    start: int
    end: int
    text: str
    nll: float
    entropy: float
    ratio: float
    token_count: int


@dataclass
class OracleResult:
    available: bool
    reason: str = ""
    model: str = ""
    observer: str = ""
    perplexity: float = 0.0
    mean_nll: float = 0.0
    mean_entropy: float = 0.0
    ratio: float = 0.0          # mean nll / mean entropy — higher is more human
    sentences: list[SentenceScore] = field(default_factory=list)
    # ((nll_mean, nll_std), (ratio_mean, ratio_std)) measured from the project's exemplars.
    # Attached by the engine after scoring so every reader — findings, report, UI — describes
    # the result against the same reference instead of silently falling back to defaults.
    calibration: tuple | None = None

    def to_dict(self) -> dict:
        return {
            "available": self.available,
            "reason": self.reason,
            "model": self.model,
            "observer": self.observer,
            "perplexity": round(self.perplexity, 3),
            "mean_nll": round(self.mean_nll, 4),
            "mean_entropy": round(self.mean_entropy, 4),
            "ratio": round(self.ratio, 4),
            "calibrated": self.calibration is not None,
            "interpretation": (
                interpret(self.mean_nll, self.ratio, self.calibration) if self.available else ""
            ),
            "sentences": [
                {
                    "index": s.index,
                    "start": s.start,
                    "end": s.end,
                    "nll": round(s.nll, 3),
                    "ratio": round(s.ratio, 3),
                    "tokens": s.token_count,
                }
                for s in self.sentences
            ],
        }


# Provisional absolute bands, used only until the knowledge base has enough human
# exemplars to calibrate against. They are anchored to the scale this oracle actually
# produces (mean_nll around 2.5 for machine-drafted marketing prose, around 4.1 for
# human business writing on the default 0.6B model) — but they rest on a handful of
# observations, not a corpus, so they are deliberately wide and are superseded the
# moment `kb_calibrate` has real exemplars to measure. Treat them as a hint, not a verdict.
PROVISIONAL_NLL = (4.00, 0.75)     # (mean, std) for human writing
PROVISIONAL_RATIO = (1.30, 0.10)


def interpret(nll: float, ratio: float, calibration: tuple | None = None) -> str:
    """Describe predictability. `calibration` is ((nll_mean, nll_std), (ratio_mean, ratio_std))."""
    (n_mean, n_std), (r_mean, r_std) = calibration or (PROVISIONAL_NLL, PROVISIONAL_RATIO)
    z = min(
        (nll - n_mean) / max(n_std, 1e-6),
        (ratio - r_mean) / max(r_std, 1e-6),
    )
    source = "your own exemplars" if calibration else "provisional defaults"
    if z >= -0.5:
        return f"human-like: as unpredictable as human writing (vs {source})"
    if z >= -1.25:
        return f"mixed: slightly more predictable than human writing (vs {source})"
    if z >= -2.25:
        return f"machine-like: notably more predictable than human writing (vs {source})"
    return f"strongly machine-like: far more predictable than human writing (vs {source})"


def _load():
    """Lazy-load MLX and the model(s). Cached for the life of the process."""
    if "error" in _STATE:
        raise RuntimeError(_STATE["error"])
    if "model" in _STATE:
        return _STATE

    try:
        import mlx.core as mx  # noqa: F401
        from mlx_lm import load
    except ImportError as e:
        _STATE["error"] = (
            f"mlx-lm not installed ({e}). Install with: uv pip install 'humanizer[oracle]' "
            "— Apple Silicon only. Analysis still runs without it; only the perplexity layer is skipped."
        )
        raise RuntimeError(_STATE["error"]) from e

    try:
        model, tokenizer = load(ORACLE_MODEL)
    except Exception as e:  # network, disk, bad repo id
        _STATE["error"] = f"could not load oracle model {ORACLE_MODEL!r}: {e}"
        raise RuntimeError(_STATE["error"]) from e

    _STATE["model"] = model
    _STATE["tokenizer"] = tokenizer
    if ORACLE_OBSERVER:
        try:
            obs_model, _ = load(ORACLE_OBSERVER)
            _STATE["observer"] = obs_model
        except Exception:
            _STATE["observer"] = None
    return _STATE


def _encode_with_offsets(tokenizer, text: str):
    """Token ids plus character offsets. Requires a HF fast tokenizer."""
    hf = getattr(tokenizer, "_tokenizer", tokenizer)
    try:
        enc = hf(text, return_offsets_mapping=True, add_special_tokens=False)
        return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    except (TypeError, KeyError, NotImplementedError):
        ids = tokenizer.encode(text) if hasattr(tokenizer, "encode") else hf.encode(text)
        return list(ids), []


def _score_window(model, ids, observer=None):
    """Return per-position (nll, entropy) for positions 1..len(ids)-1."""
    import mlx.core as mx

    x = mx.array([ids])
    logits = model(x)[0].astype(mx.float32)          # (T, V)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    probs = mx.exp(logprobs)
    entropy = -mx.sum(probs * logprobs, axis=-1)      # (T,)

    targets = mx.array(ids[1:])
    idx = mx.arange(len(ids) - 1)
    nll = -logprobs[idx, targets]                     # (T-1,)

    if observer is not None:
        obs_logits = observer(x)[0].astype(mx.float32)
        obs_lp = obs_logits - mx.logsumexp(obs_logits, axis=-1, keepdims=True)
        obs_probs = mx.exp(obs_lp)
        # Binoculars denominator: cross-entropy of performer under observer.
        cross = -mx.sum(obs_probs * logprobs, axis=-1)
        denom = cross[:-1]
    else:
        denom = entropy[:-1]

    mx.eval(nll, denom)
    return [float(v) for v in nll], [float(v) for v in denom]


def score(text: str, sentences=None) -> OracleResult:
    """Score a document. `sentences` is an optional list of humanizer.text.Sentence."""
    try:
        state = _load()
    except RuntimeError as e:
        return OracleResult(available=False, reason=str(e))

    model = state["model"]
    tokenizer = state["tokenizer"]
    observer = state.get("observer")

    ids, offsets = _encode_with_offsets(tokenizer, text)
    if len(ids) < 8:
        return OracleResult(available=False, reason="text too short to score (under 8 tokens)")

    # position -> (nll, denom), filled by sliding windows; overlap keeps the
    # first STRIDE-covered tokens conditioned on real left context.
    per_token: dict[int, tuple[float, float]] = {}
    start = 0
    while start < len(ids):
        window = ids[start:start + WINDOW]
        if len(window) < 2:
            break
        nll, denom = _score_window(model, window, observer)
        # skip re-scoring positions already covered with better context
        skip = 0 if start == 0 else (WINDOW - STRIDE)
        for i in range(skip, len(nll)):
            per_token[start + i + 1] = (nll[i], denom[i])
        if start + WINDOW >= len(ids):
            break
        start += STRIDE

    if not per_token:
        return OracleResult(available=False, reason="scoring produced no tokens")

    nlls = [v[0] for v in per_token.values()]
    denoms = [max(v[1], 1e-6) for v in per_token.values()]
    mean_nll = sum(nlls) / len(nlls)
    mean_ent = sum(denoms) / len(denoms)

    result = OracleResult(
        available=True,
        model=ORACLE_MODEL,
        observer=ORACLE_OBSERVER if observer is not None else "",
        perplexity=math.exp(min(mean_nll, 20.0)),
        mean_nll=mean_nll,
        mean_entropy=mean_ent,
        ratio=mean_nll / max(mean_ent, 1e-6),
    )

    if sentences and offsets:
        for s in sentences:
            vals = [
                per_token[i]
                for i, (a, b) in enumerate(offsets)
                if i in per_token and a >= s.start and b <= s.end
            ]
            if len(vals) < 3:
                continue
            s_nll = sum(v[0] for v in vals) / len(vals)
            s_den = sum(max(v[1], 1e-6) for v in vals) / len(vals)
            result.sentences.append(
                SentenceScore(
                    index=s.index,
                    start=s.start,
                    end=s.end,
                    text=s.text,
                    nll=s_nll,
                    entropy=s_den,
                    ratio=s_nll / max(s_den, 1e-6),
                    token_count=len(vals),
                )
            )
    return result


def findings_from(result: OracleResult, calibration: tuple | None = None):
    """Turn oracle output into Findings so it lands in the same report as everything else.

    `calibration` is ((nll_mean, nll_std), (ratio_mean, ratio_std)) measured from the
    knowledge base's human exemplars. Without it, provisional defaults are used and the
    finding says so — an uncalibrated oracle should not sound more certain than it is.
    """
    from humanizer.analysis.findings import Evidence, Finding

    if not result.available:
        return []

    (n_mean, n_std), (r_mean, r_std) = calibration or (PROVISIONAL_NLL, PROVISIONAL_RATIO)
    nll_z = (result.mean_nll - n_mean) / max(n_std, 1e-6)
    ratio_z = (result.ratio - r_mean) / max(r_std, 1e-6)
    z = min(nll_z, ratio_z)
    calibrated = calibration is not None

    out: list[Finding] = []
    if z < -1.25:
        severity = "critical" if z < -2.25 else "high"
        if not calibrated:
            # Never raise a critical flag on evidence we haven't calibrated.
            severity = "high" if z < -2.25 else "medium"
        out.append(
            Finding(
                category="perplexity",
                severity=severity,
                title=(
                    f"Text is more predictable than human writing "
                    f"(perplexity {result.perplexity:.0f}, {abs(z):.1f}σ below baseline)"
                ),
                explanation=(
                    f"A local {result.model} scored this as {interpret(result.mean_nll, result.ratio, calibration)}. "
                    "Predictability is the statistical property every classifier is ultimately built "
                    "on: the text contains few choices a language model would not itself have made. "
                    + (
                        "This baseline was measured from your own exemplars."
                        if calibrated
                        else "No calibrated baseline exists yet — this uses provisional defaults, so "
                        "treat it as a hint. Add human-written exemplars and run kb_calibrate to "
                        "measure this against your actual writing."
                    )
                    + " Either way, this is a local approximation, not a commercial detector score."
                ),
                fix=(
                    "Raise unpredictability with content, not noise: concrete numbers, proper nouns, "
                    "dates, a specific anecdote, an opinion with a stake in it. Synonym-swapping does "
                    "not move this metric — new information does."
                ),
                metric=round(result.mean_nll, 3),
                baseline=round(n_mean, 3),
                layer="oracle",
            )
        )

    # Sentence-level: flag the least surprising sentences relative to this document's
    # own distribution, so the targets are useful even when the document scores well.
    scored = [s for s in result.sentences if s.token_count >= 5]
    if len(scored) >= 6:
        cutoff = min(n_mean - n_std, sorted(s.nll for s in scored)[max(1, len(scored) // 5)])
        flagged = sorted([s for s in scored if s.nll <= cutoff], key=lambda s: s.nll)[:20]
        if flagged:
            out.append(
                Finding(
                    category="perplexity",
                    severity="medium",
                    title=f"{len(flagged)} sentence(s) the local model found almost entirely predictable",
                    explanation=(
                        "These sentences carry the least information in the piece — the model "
                        "considered nearly every word the obvious next choice. They are the "
                        "highest-value rewrite targets regardless of the document's overall score."
                    ),
                    fix="Rewrite these first. Each should end up carrying a fact, a name, or a number it currently lacks.",
                    evidence=[
                        Evidence(s.start, s.end, s.text, f"surprise {s.nll:.2f}") for s in flagged
                    ],
                    metric=float(len(flagged)),
                    layer="oracle",
                )
            )
    return out
