"""Local text embeddings.

Primary backend is model2vec (static distilled embeddings): ~30 MB, CPU-only, no
torch, milliseconds per chunk. That keeps the whole install light enough to run
on any Mac without a GPU budget.

Fallback is hashed bag-of-words. It is honestly worse — it measures lexical
overlap, not meaning — so `backend()` reports which one is live and the quality
gates loosen their meaning-preservation threshold when running on the fallback,
rather than silently passing a rewrite that drifted.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout

import numpy as np

from humanizer.config import EMBED_MODEL

_STATE: dict[str, object] = {}
FALLBACK_DIM = 512
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*")

_STOP = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that",
    "these", "those", "as", "at", "by", "from", "we", "you", "they", "our",
}


# First load may download ~30 MB from HuggingFace. A stalled download must never hang
# the MCP server, so the load runs in a worker thread with a hard deadline and degrades
# to the lexical fallback if it does not finish. The download keeps going in the
# background, so the next process start usually gets the real model from cache.
LOAD_TIMEOUT_S = float(os.environ.get("HUMANIZER_EMBED_TIMEOUT", "60"))


def _import_and_load():
    from model2vec import StaticModel

    return StaticModel.from_pretrained(EMBED_MODEL)


def _load_model2vec():
    if "tried" in _STATE:
        return _STATE.get("model")
    _STATE["tried"] = True
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            _STATE["model"] = pool.submit(_import_and_load).result(timeout=LOAD_TIMEOUT_S)
    except FuturesTimeout:
        _STATE["model"] = None
        _STATE["error"] = (
            f"loading {EMBED_MODEL} exceeded {LOAD_TIMEOUT_S:.0f}s (likely a slow first "
            "download); using the lexical fallback for now — retry once the download completes"
        )
    except Exception as e:  # not installed, or model unavailable offline
        _STATE["model"] = None
        _STATE["error"] = str(e)
    return _STATE.get("model")


def backend() -> str:
    return "model2vec" if _load_model2vec() is not None else "hashed-bow"


def backend_note() -> str:
    if backend() == "model2vec":
        return f"semantic embeddings ({EMBED_MODEL})"
    reason = _STATE.get("error", "model2vec not installed")
    return (
        f"lexical fallback (hashed bag-of-words) — {reason}. Install with "
        "`uv pip install 'humanizer[embed]'` for semantic retrieval and a "
        "meaningful similarity gate"
    )


def _hashed(text: str) -> np.ndarray:
    vec = np.zeros(FALLBACK_DIM, dtype=np.float32)
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 2]
    if not tokens:
        return vec
    counts = Counter(tokens)
    # include bigrams so word order carries a little weight
    counts.update(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
    for token, count in counts.items():
        h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")
        vec[h % FALLBACK_DIM] += 1.0 + math.log(count)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def encode(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, FALLBACK_DIM), dtype=np.float32)
    model = _load_model2vec()
    if model is not None:
        vecs = np.asarray(model.encode(texts), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / (norms + 1e-9)
    return np.vstack([_hashed(t) for t in texts])


def encode_one(text: str) -> np.ndarray:
    return encode([text])[0]


def similarity(a: str, b: str) -> float:
    vecs = encode([a, b])
    return float(np.dot(vecs[0], vecs[1]))


def similarity_threshold() -> float:
    """Meaning-preservation floor, loosened on the lexical fallback."""
    return 0.82 if backend() == "model2vec" else 0.62


def contract_floor() -> float:
    """Below this, a claim has no counterpart in the rewrite at all.

    Calibrated against measured distributions rather than intuition: with potion-base-8M,
    unrelated sentences score 0.09–0.21 and genuinely-covered-but-reworded claims score
    0.35–0.75. Static embeddings compress paraphrase similarity hard, so a floor set by
    eye lands deep inside the "covered" band and flags everything. 0.30 sits in the gap.
    """
    return 0.30 if backend() == "model2vec" else 0.22
