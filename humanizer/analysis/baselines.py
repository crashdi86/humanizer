"""Human baselines per content type.

The shipped numbers are *estimates* — reasonable priors drawn from the ranges
reported in the corpus studies cited in the spec, not measurements of your
writing. They exist so the analyzer is useful on day one with an empty KB.

As soon as `kb_exemplars` has real material, `recompute()` overwrites them with
values measured from your own prose, which is the point: "too uniform" should
mean uniform compared to how *we* write. Any metric backed by fewer than
MIN_SAMPLES exemplars keeps its shipped default.
"""

from __future__ import annotations

from dataclasses import dataclass

MIN_SAMPLES = 5

# metric -> (human_mean, human_std). Lower-is-human metrics and higher-is-human
# metrics are distinguished by DIRECTION below.
DEFAULTS: dict[str, dict[str, tuple[float, float]]] = {
    "generic": {
        "ai_words_per_1k": (6.0, 3.0),
        "construction_per_1k": (1.2, 1.0),
        "em_dash_per_1k": (2.5, 2.5),
        "sentence_len_std": (7.5, 2.0),
        "mean_sentence_len": (18.0, 4.0),
        "para_len_cv": (0.55, 0.15),
        "common_opener_ratio": (0.28, 0.08),
        "transition_per_1k": (7.0, 3.0),
        "bullet_ratio": (0.10, 0.10),
        "bold_per_1k": (1.5, 2.0),
        "trigram_repeat_ratio": (0.020, 0.010),
    },
    "blog": {
        "ai_words_per_1k": (7.0, 3.0),
        "construction_per_1k": (1.5, 1.0),
        "em_dash_per_1k": (3.5, 3.0),
        "sentence_len_std": (8.5, 2.5),
        "mean_sentence_len": (17.0, 4.0),
        "para_len_cv": (0.60, 0.18),
        "common_opener_ratio": (0.30, 0.09),
        "transition_per_1k": (8.0, 3.0),
        "bullet_ratio": (0.15, 0.12),
        "bold_per_1k": (2.5, 2.5),
        "trigram_repeat_ratio": (0.022, 0.010),
    },
    "email": {
        "ai_words_per_1k": (4.0, 2.5),
        "construction_per_1k": (0.8, 0.8),
        "em_dash_per_1k": (2.0, 2.5),
        "sentence_len_std": (6.5, 2.0),
        "mean_sentence_len": (14.0, 4.0),
        "para_len_cv": (0.65, 0.20),
        "common_opener_ratio": (0.32, 0.10),
        "transition_per_1k": (5.0, 3.0),
        "bullet_ratio": (0.08, 0.10),
        "bold_per_1k": (1.0, 1.5),
        "trigram_repeat_ratio": (0.018, 0.010),
    },
    "linkedin": {
        "ai_words_per_1k": (6.5, 3.5),
        "construction_per_1k": (1.5, 1.2),
        "em_dash_per_1k": (2.5, 3.0),
        "sentence_len_std": (7.0, 2.5),
        "mean_sentence_len": (12.0, 4.0),
        "para_len_cv": (0.75, 0.25),
        "common_opener_ratio": (0.30, 0.10),
        "transition_per_1k": (5.0, 3.0),
        "bullet_ratio": (0.12, 0.15),
        "bold_per_1k": (1.0, 2.0),
        "trigram_repeat_ratio": (0.020, 0.012),
    },
    "newsletter": {
        "ai_words_per_1k": (6.0, 3.0),
        "construction_per_1k": (1.2, 1.0),
        "em_dash_per_1k": (3.5, 3.0),
        "sentence_len_std": (8.0, 2.5),
        "mean_sentence_len": (16.0, 4.0),
        "para_len_cv": (0.65, 0.20),
        "common_opener_ratio": (0.29, 0.09),
        "transition_per_1k": (7.0, 3.0),
        "bullet_ratio": (0.14, 0.12),
        "bold_per_1k": (2.0, 2.5),
        "trigram_repeat_ratio": (0.020, 0.010),
    },
    "proposal": {
        "ai_words_per_1k": (5.5, 3.0),
        "construction_per_1k": (1.0, 0.9),
        "em_dash_per_1k": (1.5, 2.0),
        "sentence_len_std": (7.0, 2.0),
        "mean_sentence_len": (20.0, 4.0),
        "para_len_cv": (0.50, 0.15),
        "common_opener_ratio": (0.30, 0.08),
        "transition_per_1k": (8.0, 3.0),
        "bullet_ratio": (0.20, 0.15),
        "bold_per_1k": (2.0, 2.5),
        "trigram_repeat_ratio": (0.025, 0.012),
    },
    "docs": {
        "ai_words_per_1k": (4.0, 2.5),
        "construction_per_1k": (0.6, 0.7),
        "em_dash_per_1k": (1.5, 2.0),
        "sentence_len_std": (6.0, 2.0),
        "mean_sentence_len": (16.0, 4.0),
        "para_len_cv": (0.55, 0.18),
        "common_opener_ratio": (0.35, 0.10),
        "transition_per_1k": (5.0, 3.0),
        "bullet_ratio": (0.25, 0.18),
        "bold_per_1k": (3.0, 3.0),
        "trigram_repeat_ratio": (0.030, 0.015),
    },
}

# +1 means "above baseline is AI-like"; -1 means "below baseline is AI-like".
DIRECTION: dict[str, int] = {
    "ai_words_per_1k": 1,
    "construction_per_1k": 1,
    "em_dash_per_1k": 1,
    "sentence_len_std": -1,
    "mean_sentence_len": 0,      # informational only
    "para_len_cv": -1,
    "common_opener_ratio": 1,
    "transition_per_1k": 1,
    "bullet_ratio": 1,
    "bold_per_1k": 1,
    "trigram_repeat_ratio": 1,
}


@dataclass
class Baseline:
    metric: str
    mean: float
    std: float
    source: str  # "default" | "kb"

    def z(self, value: float) -> float:
        """Signed z-score, oriented so positive always means 'more AI-like'."""
        std = self.std if self.std > 1e-9 else 1e-9
        direction = DIRECTION.get(self.metric, 1)
        if direction == 0:
            return 0.0
        return direction * (value - self.mean) / std

    # A ratio is only meaningful over a modest range. Without a cap, an inverted metric
    # whose observed value is legitimately zero (one paragraph has no length variance)
    # divides by epsilon and reports hundreds of millions, which reads as a broken tool.
    MAX_RATIO = 50.0

    def ratio(self, value: float) -> float:
        """Observed/expected, oriented so >1 always means 'more AI-like'."""
        mean = self.mean if abs(self.mean) > 1e-9 else 1e-9
        if DIRECTION.get(self.metric, 1) >= 0:
            raw = value / mean
        else:
            raw = mean / value if value > 1e-6 else self.MAX_RATIO
        return min(raw, self.MAX_RATIO)


class BaselineSet:
    def __init__(self, content_type: str, overrides: dict[str, tuple[float, float, int]] | None = None):
        self.content_type = content_type if content_type in DEFAULTS else "generic"
        table = dict(DEFAULTS["generic"])
        table.update(DEFAULTS[self.content_type])
        self._b: dict[str, Baseline] = {
            k: Baseline(k, mean, std, "default") for k, (mean, std) in table.items()
        }
        for metric, (mean, std, n) in (overrides or {}).items():
            if metric in self._b and n >= MIN_SAMPLES:
                self._b[metric] = Baseline(metric, mean, std, "kb")

    def __getitem__(self, metric: str) -> Baseline:
        return self._b[metric]

    def get(self, metric: str) -> Baseline | None:
        return self._b.get(metric)

    @property
    def sources(self) -> dict[str, str]:
        return {k: v.source for k, v in self._b.items()}

    @property
    def is_calibrated(self) -> bool:
        return any(v.source == "kb" for v in self._b.values())
