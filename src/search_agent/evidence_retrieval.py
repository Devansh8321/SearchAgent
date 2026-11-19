"""Host-selected search_evidence retrieval mode (lexical / semantic / hybrid)."""

from __future__ import annotations

import os
from typing import Literal

EvidenceRetrievalMode = Literal["lexical", "semantic", "hybrid"]
EVIDENCE_RETRIEVAL_MODES = frozenset({"lexical", "semantic", "hybrid"})
DEFAULT_EVIDENCE_RETRIEVAL: EvidenceRetrievalMode = "hybrid"
RRF_K = 60


def resolve_evidence_retrieval(value: str | None = None) -> EvidenceRetrievalMode:
    """Resolve mode from explicit value, else SEARCH_AGENT_EVIDENCE_RETRIEVAL, else hybrid."""
    raw = (value if value is not None else os.environ.get("SEARCH_AGENT_EVIDENCE_RETRIEVAL") or "").strip()
    if not raw:
        return DEFAULT_EVIDENCE_RETRIEVAL
    key = raw.lower()
    if key not in EVIDENCE_RETRIEVAL_MODES:
        raise ValueError(
            f"unknown evidence retrieval mode {raw!r}; "
            f"expected one of {sorted(EVIDENCE_RETRIEVAL_MODES)}"
        )
    return key  # type: ignore[return-value]


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = RRF_K,
) -> list[str]:
    """Merge ranked id lists with RRF; higher score first.

    ``rankings`` entries are ordered best-first. Ids are opaque passage keys.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)
