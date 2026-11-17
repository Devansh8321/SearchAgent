"""Optional embedding backend for R12 semantic_relevance on search hits.

Default model: BAAI/bge-m3 (self-hosted via sentence-transformers when the
``embeddings`` extra is installed). Scores are cosine similarities used as
**prioritization hints only** — never as a rejection threshold. If embeddings
are disabled or unavailable, callers omit ``semantic_relevance`` entirely.

FAISS / session memory is out of scope here.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from typing import Any, Protocol

# Default self-hosted candidate (Remaining Features Design / owner choice).
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"

EmbedFn = Callable[[Sequence[str]], list[list[float]]]


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalizable vector per input text."""


def embeddings_enabled() -> bool:
    """Off unless SEARCH_AGENT_EMBEDDINGS is a truthy value (1/true/yes/on)."""
    raw = (os.environ.get("SEARCH_AGENT_EMBEDDINGS") or "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def embedding_model_name() -> str:
    return (os.environ.get("SEARCH_AGENT_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]. Empty or mismatched lengths → 0.0."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


class SentenceTransformerEmbedder:
    """Lazy BGE-M3 (or other) encoder via sentence-transformers."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or embedding_model_name()
        self._model: Any = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [list(map(float, row)) for row in vectors]

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for embeddings; "
                "install with: pip install 'search-agent[embeddings]'"
            ) from exc
        self._model = SentenceTransformer(self.model_name)
        return self._model


def resolve_embedder() -> Embedder | None:
    """Return a live embedder when enabled and importable; otherwise None."""
    if not embeddings_enabled():
        return None
    try:
        return SentenceTransformerEmbedder()
    except Exception:
        return None


def semantic_scores(
    query: str,
    title_snippet_pairs: Sequence[tuple[str, str]],
    embedder: Embedder,
) -> list[float | None]:
    """Cosine(query, title+snippet) per hit. Failures yield None for that batch."""
    if not title_snippet_pairs:
        return []
    texts = [query, *[f"{title}\n{snippet}" for title, snippet in title_snippet_pairs]]
    try:
        vectors = embedder.embed(texts)
    except Exception:
        return [None] * len(title_snippet_pairs)
    if len(vectors) != len(texts):
        return [None] * len(title_snippet_pairs)
    query_vec = vectors[0]
    return [round(cosine_similarity(query_vec, vec), 4) for vec in vectors[1:]]
