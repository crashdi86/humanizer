"""Reading input from text or files, and stripping tamper markers before analysis."""

from __future__ import annotations

import unicodedata
from pathlib import Path

from humanizer.analysis.lexicon import SUSPICIOUS_CHARS

MAX_CHARS = 200_000


def load(text: str | None = None, file_path: str | None = None) -> tuple[str, str]:
    """Return (text, source_label). Exactly one of text/file_path is required."""
    if text and file_path:
        raise ValueError("pass either text or file_path, not both")
    if text:
        return text[:MAX_CHARS], "inline text"
    if not file_path:
        raise ValueError("pass either text or file_path")

    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")

    if path.suffix.lower() == ".docx":
        try:
            import docx  # python-docx
        except ImportError as e:
            raise RuntimeError(
                "reading .docx needs python-docx: uv pip install 'humanizer[docs]'"
            ) from e
        document = docx.Document(str(path))
        body = "\n\n".join(p.text for p in document.paragraphs if p.text.strip())
        return body[:MAX_CHARS], path.name

    return path.read_text(encoding="utf-8", errors="replace")[:MAX_CHARS], path.name


def clean(text: str) -> tuple[str, dict]:
    """Strip invisible/homoglyph tamper markers. Reports what it removed."""
    removed: dict[str, int] = {}
    out = unicodedata.normalize("NFKC", text)
    for ch, name in SUSPICIOUS_CHARS.items():
        count = out.count(ch)
        if not count:
            continue
        removed[name] = count
        # Homoglyphs map to their Latin equivalent; invisibles just go.
        replacement = {"е": "e", "а": "a", "о": "o", "р": "p", "с": "c"}.get(ch, "")
        if ch == " ":
            replacement = " "
        out = out.replace(ch, replacement)
    return out, removed
