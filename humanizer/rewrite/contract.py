"""Step 1 of the pipeline: extract what a rewrite is not allowed to lose.

A "meaning contract" is the checklist a section's rewrite must satisfy. It is
deliberately mechanical — entities, numbers, quotes, links, and the claim
sentences — because these are the things that quietly disappear when a model
rewrites freely, and meaning drift is the #1 complaint about every commercial
humanizer (spec §12.2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from humanizer.text import Document, Section, preserved_tokens

# Single spaces only between words — `\s+` would let an entity run across a line break
# and swallow the first word of the next paragraph.
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z0-9]+(?:[-'’][A-Za-z]+)?)(?:[ ][A-Z][a-z0-9]+){0,3}\b")
_STOP_ENTITY = {
    "The", "This", "That", "These", "Those", "It", "We", "You", "They", "I",
    "In", "On", "At", "By", "For", "With", "But", "And", "Our", "Their", "His",
    "Her", "As", "If", "When", "While", "After", "Before", "However", "Moreover",
    "Furthermore", "Additionally", "Finally", "First", "Second", "Third",
}


@dataclass
class SectionContract:
    index: int
    title: str
    start: int
    end: int
    text: str
    word_count: int
    claims: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    quotes: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "section_index": self.index,
            "title": self.title,
            "word_count": self.word_count,
            "must_survive": {
                "claims": self.claims,
                "entities": self.entities,
                "numbers_verbatim": self.numbers,
                "quotes_verbatim": self.quotes,
                "urls_verbatim": self.urls,
                "seo_keywords": self.keywords,
            },
        }


def _norm(s: str) -> str:
    """Collapse the source's hard line wrapping so the brief reads as prose."""
    return re.sub(r"\s+", " ", s).strip()


def _entities(text: str, exclude: str = "") -> list[str]:
    found: list[str] = []
    skip = {w.lower() for w in _norm(exclude).split()} if exclude else set()
    for m in _ENTITY_RE.finditer(text):
        phrase = m.group(0).strip()
        head = phrase.split()[0]
        # A capitalized word that only ever appears at a sentence start is not an entity.
        if head in _STOP_ENTITY and len(phrase.split()) == 1:
            continue
        if m.start() > 0 and text[max(0, m.start() - 2):m.start()].strip() in ("", ".", "!", "?"):
            if len(phrase.split()) == 1:
                continue
        if len(phrase) < 3:
            continue
        # The heading is already carried as the section title; don't repeat it as an entity.
        if skip and all(w.lower() in skip for w in phrase.split()):
            continue
        found.append(phrase)
    seen, out = set(), []
    for e in found:
        if e.lower() not in seen:
            seen.add(e.lower())
            out.append(e)
    return out[:25]


def _claims(section: Section) -> list[str]:
    """Sentences that assert something a reader could disagree with or act on."""
    out = []
    for s in section.sentences:
        if s.word_count < 6:
            continue
        text = _norm(s.text)
        # Skip pure transitions and section-summary restatements.
        if re.match(r"^(?:in conclusion|in summary|to sum up|overall|ultimately)\b", text, re.I):
            continue
        has_substance = bool(
            re.search(r"\d", text)
            or re.search(r"\b(?:is|are|was|were|will|can|should|must|does|do|has|have|reduces?|increases?|costs?|takes?|means?)\b", text, re.I)
        )
        if has_substance:
            out.append(text)
    return out[:20]


def _keywords(text: str, top: int = 8) -> list[str]:
    """Cheap SEO keyword proxy: most frequent non-stopword bigrams and unigrams."""
    from collections import Counter

    stop = {
        "the", "and", "for", "with", "that", "this", "from", "your", "you", "our",
        "are", "was", "were", "have", "has", "can", "will", "not", "but", "all",
        "more", "than", "into", "when", "what", "how", "why", "who", "they", "their",
        "its", "it's", "about", "which", "these", "those", "also", "been", "were",
    }
    words = [w for w in re.findall(r"[a-z][a-z\-]{2,}", text.lower()) if w not in stop]
    counts = Counter(words)
    bigrams = Counter(
        f"{a} {b}" for a, b in zip(words, words[1:])
    )
    picks = [w for w, c in bigrams.most_common(12) if c >= 3][:5]
    picks += [w for w, c in counts.most_common(20) if c >= 4 and w not in " ".join(picks)][:top]
    return picks[:top]


def build(doc: Document, *, seo_keywords: list[str] | None = None) -> list[SectionContract]:
    doc_keywords = seo_keywords if seo_keywords is not None else _keywords(doc.text)
    contracts: list[SectionContract] = []
    for section in doc.sections:
        text = doc.text[section.start:section.end]
        if not text.strip():
            continue
        tokens = preserved_tokens(text)
        contracts.append(
            SectionContract(
                index=section.index,
                title=section.title,
                start=section.start,
                end=section.end,
                text=text,
                word_count=section.word_count,
                claims=_claims(section),
                entities=_entities(text, exclude=section.title),
                numbers=[n.strip() for n in tokens["numbers"] if n.strip()][:20],
                quotes=[_norm(q) for q in tokens["quotes"][:10]],
                urls=tokens["urls"][:10],
                keywords=[k for k in doc_keywords if k.lower() in text.lower()],
            )
        )
    return contracts
