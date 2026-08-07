"""Tokenization, sentence/paragraph/section segmentation, and span bookkeeping.

Everything downstream reports character offsets into the *original* string, so
the report can highlight exact spans. Segmenters therefore never mutate text —
they only return offsets.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Abbreviations that must not end a sentence.
_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "eg", "ie",
    "inc", "ltd", "co", "corp", "dept", "est", "fig", "no", "approx", "al",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "u.s", "u.k", "e.g", "i.e",
}

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
_SENT_END_RE = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s|$)")


@dataclass
class Span:
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class Sentence(Span):
    text: str
    index: int
    para_index: int
    words: list[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return len(self.words)


@dataclass
class Paragraph(Span):
    text: str
    index: int
    is_heading: bool = False
    is_bullet: bool = False
    sentences: list[Sentence] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(s.word_count for s in self.sentences)


@dataclass
class Section:
    """A heading plus the paragraphs beneath it. Docs with no headings get one section."""

    index: int
    title: str
    start: int
    end: int
    paragraphs: list[Paragraph] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(p.word_count for p in self.paragraphs)

    @property
    def sentences(self) -> list[Sentence]:
        return [s for p in self.paragraphs for s in p.sentences]


@dataclass
class Document:
    text: str
    paragraphs: list[Paragraph]
    sections: list[Section]

    @property
    def sentences(self) -> list[Sentence]:
        return [s for p in self.paragraphs for s in p.sentences]

    @property
    def word_count(self) -> int:
        return len(words(self.text))


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def normalize_for_match(text: str) -> str:
    """Lowercase and fold typographic variants so phrase patterns match either form."""
    t = unicodedata.normalize("NFKC", text).lower()
    return (
        t.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("—", "--")
        .replace("–", "-")
    )


def split_sentences(text: str, offset: int, para_index: int, start_index: int) -> list[Sentence]:
    """Offset-preserving sentence split. Conservative around abbreviations and decimals."""
    out: list[Sentence] = []
    cursor = 0
    idx = start_index
    for m in _SENT_END_RE.finditer(text):
        end = m.end()
        head = text[cursor:end]
        tail = head.rstrip()
        # "No. 4" / "Dr." should not terminate a sentence. Decimals need no special case:
        # _SENT_END_RE already requires whitespace after the period, so the "." in "3.5"
        # never matches — while a year ending a sentence ("…in 2019.") legitimately does.
        token = re.split(r"[\s(\[]", tail.rstrip(".!?\"'”’)]"))[-1].lower().strip(".")
        if token in _ABBREV:
            continue
        chunk = text[cursor:end]
        if chunk.strip():
            lead = len(chunk) - len(chunk.lstrip())
            out.append(
                Sentence(
                    start=offset + cursor + lead,
                    end=offset + end,
                    text=chunk.strip(),
                    index=idx,
                    para_index=para_index,
                    words=words(chunk),
                )
            )
            idx += 1
        cursor = end
    remainder = text[cursor:]
    if remainder.strip():
        lead = len(remainder) - len(remainder.lstrip())
        out.append(
            Sentence(
                start=offset + cursor + lead,
                end=offset + len(text),
                text=remainder.strip(),
                index=idx,
                para_index=para_index,
                words=words(remainder),
            )
        )
    return out


def parse(text: str) -> Document:
    """Segment raw text (plain or markdown) into paragraphs, sentences, and sections."""
    paragraphs: list[Paragraph] = []
    sent_index = 0
    pos = 0
    for raw in re.split(r"\n\s*\n", text):
        start = text.find(raw, pos)
        if start < 0:  # defensive; split output is always present
            start = pos
        pos = start + len(raw)
        stripped = raw.strip()
        if not stripped:
            continue
        lead = len(raw) - len(raw.lstrip())
        p = Paragraph(
            start=start + lead,
            end=start + len(raw.rstrip()),
            text=stripped,
            index=len(paragraphs),
            is_heading=bool(re.match(r"^\s*(#{1,6}\s|\*\*[^*]+\*\*\s*$)", raw)),
            is_bullet=bool(re.match(r"^\s*([-*+•]|\d+[.)])\s", raw)),
        )
        body = stripped
        body_offset = p.start
        if p.is_heading:
            m = re.match(r"^#{1,6}\s*", stripped)
            if m:
                body = stripped[m.end():]
                body_offset = p.start + m.end()
        p.sentences = split_sentences(body, body_offset, p.index, sent_index)
        sent_index += len(p.sentences)
        paragraphs.append(p)

    sections: list[Section] = []
    current: Section | None = None
    for p in paragraphs:
        if p.is_heading or current is None:
            title = p.text.lstrip("#").strip().strip("*") if p.is_heading else "(untitled)"
            current = Section(index=len(sections), title=title, start=p.start, end=p.end)
            sections.append(current)
            if p.is_heading:
                continue
        current.paragraphs.append(p)
        current.end = p.end

    return Document(text=text, paragraphs=paragraphs, sections=sections)


def preserved_tokens(text: str) -> dict[str, list[str]]:
    """Items a rewrite must carry through byte-identical (spec §7 step 5)."""
    return {
        "numbers": re.findall(r"(?<![\w/])\$?\d[\d,]*\.?\d*\s?%?", text),
        "urls": re.findall(r"https?://[^\s)\]>\"']+", text),
        "quotes": re.findall(r"[\"“]([^\"”]{12,})[\"”]", text),
        "emails": re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", text),
    }
