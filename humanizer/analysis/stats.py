"""Statistical metrics: burstiness, uniformity, repetition, density.

All values are computed once into a Metrics object and then compared against
baselines by the rules layer, so nothing is measured twice.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from humanizer.text import Document, normalize_for_match, words

TRANSITIONS = {
    "however", "moreover", "furthermore", "additionally", "consequently",
    "therefore", "nevertheless", "nonetheless", "meanwhile", "similarly",
    "conversely", "subsequently", "accordingly", "thus", "hence", "indeed",
    "notably", "importantly", "ultimately", "overall", "finally",
}

GENERIC_OPENERS = {"the", "this", "these", "it", "there", "in", "by", "as", "while", "with"}


@dataclass
class Metrics:
    word_count: int = 0
    sentence_count: int = 0
    paragraph_count: int = 0
    section_count: int = 0

    ai_words_per_1k: float = 0.0
    construction_per_1k: float = 0.0
    em_dash_per_1k: float = 0.0
    curly_quote_count: int = 0
    bold_per_1k: float = 0.0
    bullet_ratio: float = 0.0

    mean_sentence_len: float = 0.0
    sentence_len_std: float = 0.0
    sentence_len_min: int = 0
    sentence_len_max: int = 0
    para_len_cv: float = 0.0
    section_len_cv: float = 0.0

    common_opener_ratio: float = 0.0
    opener_counts: Counter = field(default_factory=Counter)
    transition_per_1k: float = 0.0
    trigram_repeat_ratio: float = 0.0
    repeated_trigrams: list[tuple[str, int]] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("opener_counts", "repeated_trigrams")
        }
        d["top_openers"] = self.opener_counts.most_common(6)
        d["repeated_trigrams"] = self.repeated_trigrams[:10]
        return d


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def _cv(vals: list[float]) -> float:
    """Coefficient of variation — scale-free uniformity measure."""
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return _std(vals) / mean if mean > 0 else 0.0


def compute(doc: Document, ai_word_hits: int, construction_hits: int) -> Metrics:
    m = Metrics()
    text = doc.text
    all_words = words(text)
    m.word_count = len(all_words)
    per_1k = 1000.0 / max(m.word_count, 1)

    sentences = [s for s in doc.sentences if s.word_count > 0]
    m.sentence_count = len(sentences)
    m.paragraph_count = len(doc.paragraphs)
    m.section_count = len(doc.sections)

    m.ai_words_per_1k = ai_word_hits * per_1k
    m.construction_per_1k = construction_hits * per_1k

    m.em_dash_per_1k = (text.count("—") + text.count("–")) * per_1k
    m.curly_quote_count = sum(text.count(c) for c in "“”‘’")
    m.bold_per_1k = len(re.findall(r"\*\*[^*\n]+\*\*", text)) * per_1k

    body_paras = [p for p in doc.paragraphs if not p.is_heading]
    if body_paras:
        m.bullet_ratio = sum(1 for p in body_paras if p.is_bullet) / len(body_paras)

    lengths = [float(s.word_count) for s in sentences]
    if lengths:
        m.mean_sentence_len = sum(lengths) / len(lengths)
        m.sentence_len_std = _std(lengths)
        m.sentence_len_min = int(min(lengths))
        m.sentence_len_max = int(max(lengths))

    prose = [p for p in body_paras if not p.is_bullet and p.word_count > 0]
    m.para_len_cv = _cv([float(p.word_count) for p in prose])
    m.section_len_cv = _cv([float(s.word_count) for s in doc.sections if s.word_count > 0])

    openers = Counter()
    for s in sentences:
        if s.words:
            openers[s.words[0].lower()] += 1
    m.opener_counts = openers
    if sentences:
        generic = sum(c for w, c in openers.items() if w in GENERIC_OPENERS)
        m.common_opener_ratio = generic / len(sentences)

    lowered = [w.lower() for w in all_words]
    m.transition_per_1k = sum(1 for w in lowered if w in TRANSITIONS) * per_1k

    if len(lowered) >= 3:
        trigrams = Counter(
            " ".join(lowered[i:i + 3]) for i in range(len(lowered) - 2)
        )
        repeats = [(g, c) for g, c in trigrams.items() if c > 1]
        repeats.sort(key=lambda x: -x[1])
        m.repeated_trigrams = repeats[:20]
        m.trigram_repeat_ratio = sum(c - 1 for _, c in repeats) / max(len(trigrams), 1)

    return m


def uniform_run(sentences, tolerance: int = 3, min_run: int = 4) -> list[list]:
    """Find runs of consecutive sentences whose lengths cluster tightly.

    This is what "12 sentences of near-identical length in §2" in the spec means:
    a whole-doc stddev can look fine while a passage is metronomic.
    """
    runs: list[list] = []
    current: list = []
    for s in sentences:
        if not current:
            current = [s]
            continue
        window = [x.word_count for x in current] + [s.word_count]
        if max(window) - min(window) <= tolerance:
            current.append(s)
        else:
            if len(current) >= min_run:
                runs.append(current)
            current = [s]
    if len(current) >= min_run:
        runs.append(current)
    return runs


def summary_sentences(doc: Document) -> list:
    """Section-ending sentences that restate rather than advance.

    Heuristic: last sentence of a section that opens with an abstract subject or
    a summarizing connective, and contains no number, name, or quote.
    """
    out = []
    lead = re.compile(
        r"^(?:this|these|that|it|by|in (?:conclusion|short|summary)|ultimately|"
        r"overall|together|as (?:such|a result)|the (?:key|takeaway|result|bottom))\b",
        re.IGNORECASE,
    )
    for section in doc.sections:
        sents = [s for s in section.sentences if s.word_count >= 6]
        if len(sents) < 2:
            continue
        last = sents[-1]
        norm = normalize_for_match(last.text)
        has_specific = bool(re.search(r"\d|\"|[A-Z][a-z]+ [A-Z]", last.text))
        if lead.match(norm) and not has_specific:
            out.append(last)
    return out
