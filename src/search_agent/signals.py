"""Lightweight search-hit annotations for R12/R13.

``lexical_relevance`` is a deterministic overlap heuristic, not a calibrated
probability. Optional ``semantic_relevance`` is cosine similarity from an
embedding model (default BGE-M3 when enabled) — a prioritization hint only;
hits are never dropped or reordered by score. ``seen_before`` /
``already_fetched`` are run-scoped research-history flags, not full
evidence-novelty detection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from .embeddings import Embedder

# Tokenize query/title/snippet; keep CamelCase / error-like identifiers intact.
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_./+-]{1,}|[0-9]+[A-Za-z][A-Za-z0-9_./+-]*")
_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "from",
        "by",
        "is",
        "are",
        "be",
        "as",
        "at",
        "into",
        "via",
        "how",
        "what",
        "when",
        "where",
        "which",
        "this",
        "that",
        "these",
        "those",
        "find",
        "search",
        "about",
        "using",
        "use",
        "vs",
    }
)
_GITHUB_ISSUE = re.compile(
    r"^https?://(?:www\.)?github\.com/[^/]+/[^/]+/(?:issues|pull)/\d+", re.I
)
_STACKOVERFLOW = re.compile(
    r"^https?://(?:www\.)?stackoverflow\.com/(?:questions|q)/\d+", re.I
)
_ACADEMIC_HOST = re.compile(
    r"(?:^|\.)(?:arxiv\.org|openalex\.org|doi\.org|acm\.org|ieee\.org|nature\.com|"
    r"sciencedirect\.com|springer\.com|pubmed\.ncbi\.nlm\.nih\.gov)$",
    re.I,
)
_DOCS_HOST = re.compile(
    r"(?:^|\.)(?:docs\.|readthedocs\.io$|developer\.|dev\.|help\.|support\.)",
    re.I,
)
_DOCS_PATH = re.compile(r"/(?:docs?|documentation|manual|reference)(?:/|$)", re.I)


def normalize_url(url: str) -> str:
    """Conservative URL key for run-scoped history (scheme/host/path; drop fragment)."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    scheme = (parts.scheme or "https").lower()
    host = (parts.hostname or "").lower()
    if not host and "://" not in raw:
        # Relative or opaque; keep stripped form.
        return raw.rstrip("/")
    port = parts.port
    netloc = host
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"
    path = parts.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    # Drop tracking query params; keep other query (issue filters can matter).
    query = parts.query
    if query:
        kept = []
        for pair in query.split("&"):
            key = pair.split("=", 1)[0].lower()
            if key in {"utm_source", "utm_medium", "utm_campaign", "utm_content", "utm_term", "ref"}:
                continue
            kept.append(pair)
        query = "&".join(kept)
    return urlunsplit((scheme, netloc, path, query, ""))


def query_terms(query: str) -> list[str]:
    """Extract overlap tokens; prefer longer / identifier-like terms."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN.finditer(query or ""):
        token = match.group(0)
        key = token.lower()
        if key in _STOP or len(key) < 2:
            continue
        if key not in seen:
            seen.add(key)
            found.append(token)
    return found


def lexical_overlap(query: str, title: str, snippet: str) -> tuple[float, list[str]]:
    """Return (heuristic score in [0,1], matched query terms in query order).

    Score = weighted matched query terms / weighted query terms.
    Identifier-like tokens (mixed case, underscore, digits, dots) weigh 2.0; others 1.0.
    Empty query → (0.0, []).
    """
    terms = query_terms(query)
    if not terms:
        return 0.0, []
    haystack = f"{title or ''}\n{snippet or ''}".lower()
    matched: list[str] = []
    weight_q = 0.0
    weight_m = 0.0
    for term in terms:
        weight = 2.0 if _identifier_like(term) else 1.0
        weight_q += weight
        if term.lower() in haystack:
            matched.append(term)
            weight_m += weight
    if weight_q <= 0:
        return 0.0, []
    return round(weight_m / weight_q, 4), matched


def _identifier_like(term: str) -> bool:
    if "_" in term or "." in term or "/" in term or "-" in term:
        return True
    if any(ch.isdigit() for ch in term):
        return True
    letters = [ch for ch in term if ch.isalpha()]
    return bool(letters) and any(ch.isupper() for ch in letters[1:])


def classify_source_type(url: str, provider: str | None = None) -> str:
    """Classify a hit from provider and URL structure (role label, not a quality score)."""
    provider = (provider or "").strip().lower()
    if provider == "github_issues" or _GITHUB_ISSUE.match(url or ""):
        return "github_issue"
    if provider == "stackoverflow" or _STACKOVERFLOW.match(url or ""):
        return "stackoverflow"
    if provider == "academic":
        return "academic"
    host = (urlsplit(url or "").hostname or "").lower()
    if host and _ACADEMIC_HOST.search(host):
        return "academic"
    if host and (_DOCS_HOST.search(host) or _DOCS_PATH.search(urlsplit(url or "").path or "")):
        # Common official-docs patterns; still a heuristic label.
        if host.endswith((".gov", ".edu")) or host.startswith("docs.") or "readthedocs.io" in host:
            return "official_docs"
        if any(
            host == root or host.endswith("." + root)
            for root in ("python.org", "pytorch.org", "kubernetes.io", "sqlite.org", "openssl.org")
        ):
            return "official_docs"
    return "web"


@dataclass
class RunURLTracker:
    """Per-research-run URL history for R13 flags only."""

    _seen: set[str] = field(default_factory=set)
    _web_fetched: set[str] = field(default_factory=set)

    def annotate_search(
        self,
        hits: list[dict[str, Any]],
        *,
        query: str,
        provider: str,
        embedder: Embedder | None = None,
    ) -> list[dict[str, Any]]:
        """Annotate hits in provider order; snapshot seen set before the whole batch.

        When ``embedder`` is set, adds ``semantic_relevance`` (cosine) per hit.
        Provider order is unchanged; no hit is removed for a low score.
        """
        prior_seen = set(self._seen)
        titles_snippets = [
            (str(hit.get("title") or ""), str(hit.get("snippet") or "")) for hit in hits
        ]
        semantic: list[float | None] = [None] * len(hits)
        if embedder is not None and hits:
            from .embeddings import semantic_scores

            semantic = semantic_scores(query, titles_snippets, embedder)

        annotated: list[dict[str, Any]] = []
        batch_keys: list[str] = []
        for index, hit in enumerate(hits):
            url = str(hit.get("url") or "")
            key = normalize_url(url)
            title, snippet = titles_snippets[index]
            score, matched = lexical_overlap(query, title, snippet)
            signals: dict[str, Any] = {
                "lexical_relevance": score,
                "matched_terms": matched,
                "source_type": classify_source_type(url, provider),
                "seen_before": bool(key) and key in prior_seen,
                "already_fetched": bool(key) and key in self._web_fetched,
            }
            if index < len(semantic) and semantic[index] is not None:
                signals["semantic_relevance"] = semantic[index]
            annotated.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "signals": signals,
                }
            )
            if key:
                batch_keys.append(key)
        self._seen.update(batch_keys)
        return annotated

    def mark_web_fetched(self, *urls: str) -> None:
        """Record URLs successfully acquired via web_fetch (requested and/or final).

        Does not update ``_seen``: ``seen_before`` means an earlier *search* call,
        not a direct fetch (R13).
        """
        for url in urls:
            key = normalize_url(url)
            if key:
                self._web_fetched.add(key)
