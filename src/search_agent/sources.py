"""Search, source reading, and the on-disk store of every source that was read.

The model never sees a source that is not stored here first, so a citation can
only point at text this process actually fetched.

GitHub issues and Stack Overflow questions are searched and read through their
official APIs: the HTML pages load comments lazily or refuse non-browser clients.

Host fetch controls enforced here (V5.1):
- Only http(s) URLs; URLs matching a run's `blocked` substrings are refused.
- Every resolved address must be globally routable (`ipaddress.is_global`); private,
  loopback and link-local targets are refused before the request.
- Proxy or access-control interstitial pages are rejected as sources.
- Fetched bytes are stored with their SHA-256 before any citation can refer to them.

Known limits: the address check and the request resolve the host separately, so a DNS
rebinding race is not fully closed. Redirect targets are checked as they are followed.
"""

from __future__ import annotations

import hashlib
import html
import io
import ipaddress
import json
import os
import re
import socket
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlsplit, urlunsplit

import httpx

MAX_BYTES = 16 * 1024**2
USER_AGENT = "search-agent/0.1 (+research)"
SEARCH_SOURCES = ("web", "github_issues", "stackoverflow", "academic")
TITLE_MAX_CHARS = 120
_TITLE_TAG = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_MD_HEADING = re.compile(r"^\s{0,3}#{1,3}\s+(.+)$", re.MULTILINE)
GITHUB_API = "https://api.github.com"
STACK_API = "https://api.stackexchange.com/2.3"
OPENALEX_API = "https://api.openalex.org/works"
GITHUB_ISSUE = re.compile(r"https?://github\.com/([^/]+)/([^/]+)/(?:issues|pull)/(\d+)")
STACK_QUESTION = re.compile(r"https?://stackoverflow\.com/(?:questions|q)/(\d+)")

# A proxy or bot wall answers with its own page instead of the source. Match the
# page title or the landing path only: a real source may discuss these phrases.
INTERCEPTION_TITLE = re.compile(
    r"<title[^>]*>\s*(?:HIS Proxy Notification|Just a moment\.\.\.|Attention Required!"
    r"|Access Denied|Web Page Blocked|Request Blocked|Security Check|[^<]*captcha)[^<]*</title>",
    re.IGNORECASE,
)
INTERCEPTION_PATH = re.compile(r"^/(?:proxycontrolwarn|cdn-cgi/challenge-platform)/", re.IGNORECASE)

# Short HTML that still looks like a JS app shell (local-deep-research style).
SPA_TEXT_THRESHOLD = 200
SPA_SIGNALS = (
    'id="root"',
    "id='root'",
    'id="app"',
    "id='app'",
    "__NEXT_DATA__",
    "__NUXT__",
    "enable JavaScript",
    "enable javascript",
    "requires javascript",
    "noscript",
)

Scrape = Callable[[str, Sequence[str]], tuple[str, str]]


class SourceError(RuntimeError):
    """A search or a read failed; the message is safe to show the model."""


def is_blocked(url: str, blocked: Sequence[str]) -> bool:
    return any(part.lower() in url.lower() for part in blocked)


# Locator fields a source-bearing catalog record may carry (requested, final and origin URLs).
_LOCATOR_FIELDS = ("url", "requested_url", "final_url", "origin_url")


def normalize_blocked(patterns: Sequence[str] | None) -> tuple[str, ...]:
    """Trimmed, non-empty blocked substrings. An empty pattern would match every locator, so
    blank entries are dropped here and rejected at the CLI boundary."""
    out: list[str] = []
    for part in patterns or ():
        text = str(part).strip()
        if text and text not in out:
            out.append(text)
    return tuple(out)


def is_blocked_record(record: dict[str, Any], blocked: Sequence[str]) -> bool:
    """True when any locator field of a source-bearing record matches a blocked substring.

    Uses the same case-insensitive matcher as live search and fetch, so one list governs both.
    """
    if not blocked:
        return False
    return any(
        is_blocked(str(record.get(field) or ""), blocked)
        for field in _LOCATOR_FIELDS
        if record.get(field)
    )


def _check_public(url: str, blocked: Sequence[str]) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise SourceError("only http(s) URLs can be fetched")
    if is_blocked(url, blocked):
        raise SourceError("this source is blocked for this run")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except OSError as exc:
        raise SourceError("hostname does not resolve") from exc
    if any(not ipaddress.ip_address(info[4][0]).is_global for info in infos):
        raise SourceError("only public hosts can be fetched")


def reject_interception(final_url: str, body: bytes) -> None:
    head = body[:8192].decode("utf-8", errors="replace")
    if INTERCEPTION_PATH.search(urlparse(final_url).path) or INTERCEPTION_TITLE.search(head):
        raise SourceError(
            "a proxy or access-control page was returned instead of the source; "
            "do not retry this URL, use a different source"
        )


def _get(
    url: str,
    blocked: Sequence[str] = (),
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[str, bytes, str]:
    """GET one public URL. Returns (final URL, body, content type)."""

    def check(request: httpx.Request) -> None:  # runs for every redirect hop too
        _check_public(str(request.url), blocked)

    try:
        with (
            httpx.Client(
                follow_redirects=True,
                timeout=30,
                headers={"User-Agent": USER_AGENT, **(headers or {})},
                event_hooks={"request": [check]},
            ) as client,
            client.stream("GET", url, params=params) as response,
        ):
            body = b""
            for chunk in response.iter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    raise SourceError("the response exceeds 16 MiB")
            reject_interception(str(response.url), body)
            if response.headers.get("x-ratelimit-remaining") == "0" or response.status_code == 429:
                raise SourceError(f"{response.url.host} rate limit reached; use another source")
            if response.status_code >= 400:
                raise SourceError(f"the site returned HTTP {response.status_code}")
            return str(response.url), body, response.headers.get("content-type", "")
    except httpx.HTTPError as exc:
        raise SourceError(f"the request failed ({type(exc).__name__})") from exc


def _json(url: str, blocked: Sequence[str] = (), **kwargs: Any) -> Any:
    try:
        return json.loads(_get(url, blocked, **kwargs)[1])
    except ValueError as exc:
        raise SourceError("the API returned invalid JSON") from exc


def _github_headers() -> dict[str, str]:
    token = os.environ.get("GITHUB_TOKEN")  # without it: 10 searches/min, 60 reads/hour
    return {"Accept": "application/vnd.github+json"} | (
        {"Authorization": f"Bearer {token}"} if token else {}
    )


def _stack_params(**params: Any) -> dict[str, Any]:
    key = os.environ.get("STACKEXCHANGE_KEY")  # without it: 300 requests/day
    return {"site": "stackoverflow", **params} | ({"key": key} if key else {})


# Pace outbound SearXNG queries so Brave/DDG are less likely to 429/CAPTCHA.
# This is not SearXNG server.limiter (that 429s the agent on loopback).
_searxng_lock = threading.Lock()
_searxng_last_request = 0.0


def _searxng_min_interval_sec() -> float:
    raw = (os.environ.get("SEARXNG_MIN_INTERVAL_SEC") or "2").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 2.0


def _pace_searxng() -> None:
    """Sleep so successive web searches respect SEARXNG_MIN_INTERVAL_SEC."""
    global _searxng_last_request
    interval = _searxng_min_interval_sec()
    with _searxng_lock:
        now = time.monotonic()
        wait = interval - (now - _searxng_last_request)
        if wait > 0:
            time.sleep(wait)
        _searxng_last_request = time.monotonic()


def _searxng_base() -> str:
    """Base URL of the private SearXNG instance (no trailing slash)."""
    raw = (os.environ.get("SEARXNG_URL") or "").strip().rstrip("/")
    if not raw:
        raise SourceError(
            "SEARXNG_URL is not set; start searxng/docker-compose.yml and set "
            "SEARXNG_URL=http://127.0.0.1:8080"
        )
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise SourceError("SEARXNG_URL must be an http(s) URL")
    return raw


def _searxng_search(query: str, limit: int) -> list[tuple[str, str, str]]:
    """Query local SearXNG. Bypasses the public-host check used for web_fetch."""
    _pace_searxng()
    base = _searxng_base()
    url = f"{base}/search"
    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=30,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            response = client.get(url, params={"q": query, "format": "json"})
    except httpx.HTTPError as exc:
        raise SourceError(
            f"SearXNG request failed ({type(exc).__name__}); "
            "is searxng/docker-compose.yml running?"
        ) from exc
    if response.status_code >= 400:
        raise SourceError(f"SearXNG returned HTTP {response.status_code}")
    try:
        data = response.json()
    except ValueError as exc:
        raise SourceError(
            "SearXNG returned non-JSON; enable json in searxng/core-config/settings.yml"
        ) from exc
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        raise SourceError("SearXNG JSON is missing a results list")
    hits: list[tuple[str, str, str]] = []
    for row in results:
        if not isinstance(row, dict) or not row.get("url"):
            continue
        title = str(row.get("title") or "")
        snippet = str(row.get("content") or title)
        hits.append((title, str(row["url"]), snippet))
        if len(hits) >= limit:
            break
    return hits


def search(query: str, source: str = "web", limit: int = 8) -> list[dict[str, str]]:
    """Search one source. Every hit is {title, url, snippet}."""
    if source == "github_issues":
        found = _json(
            f"{GITHUB_API}/search/issues",
            params={"q": query, "per_page": limit},
            headers=_github_headers(),
        )
        hits = [
            (
                i["title"],
                i["html_url"],
                f"{i['state']}, {i['comments']} comments. {i.get('body') or ''}",
            )
            for i in found["items"]
        ]
    elif source == "stackoverflow":
        found = _json(
            f"{STACK_API}/search/advanced",
            params=_stack_params(q=query, pagesize=limit, sort="relevance", order="desc"),
        )
        hits = [
            (
                html.unescape(i["title"]),
                i["link"],
                f"score {i['score']}, {i['answer_count']} answers"
                f"{', one accepted' if i.get('accepted_answer_id') else ''}, "
                f"tags: {' '.join(i['tags'])}",
            )
            for i in found["items"]
        ]
    elif source == "academic":
        found = _json(
            OPENALEX_API,
            params={
                "search": query,
                "per-page": limit,
                "select": "id,doi,title,publication_year,cited_by_count,open_access,"
                "abstract_inverted_index",
            },
        )
        hits = []
        for work in found["results"]:
            index = work.get("abstract_inverted_index") or {}
            words = sorted(
                (position, word) for word, places in index.items() for position in places
            )
            hits.append(
                (
                    work.get("title") or "",
                    (work.get("open_access") or {}).get("oa_url") or work.get("doi") or work["id"],
                    f"{work.get('publication_year')}, cited by {work.get('cited_by_count')}. "
                    + " ".join(word for _, word in words),
                )
            )
    elif source == "web":
        hits = _searxng_search(query, limit)
    else:
        raise SourceError(f"source must be one of {', '.join(SEARCH_SOURCES)}")
    return [{"title": str(t)[:200], "url": u, "snippet": str(s)[:400]} for t, u, s in hits]


def extract_text(body: bytes, content_type: str) -> str:
    """Readable text of a PDF, an HTML page, or a plain-text response."""
    if body.startswith(b"%PDF") or "pdf" in content_type:
        from pypdf import PdfReader

        text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(body)).pages)
    elif "html" in content_type or body.lstrip()[:1] == b"<":
        import trafilatura

        text = trafilatura.extract(body, include_tables=True, favor_recall=True) or ""
    else:
        text = body.decode("utf-8", errors="replace")
    if not text.strip():
        raise SourceError("the page has no readable text (empty, blocked, or image-only)")
    return text


def _read_github_issue(
    owner: str, repo: str, number: str, blocked: Sequence[str]
) -> tuple[str, str]:
    base = f"{GITHUB_API}/repos/{owner}/{repo}/issues/{number}"
    issue = _json(base, blocked, headers=_github_headers())
    comments = (
        _json(f"{base}/comments", blocked, params={"per_page": 100}, headers=_github_headers())
        if issue["comments"]
        else []
    )
    labels = ", ".join(label["name"] for label in issue["labels"]) or "none"
    parts = [
        f"# {issue['title']}",
        f"{issue['state']}, opened by {issue['user']['login']} on {issue['created_at'][:10]}, "
        f"labels: {labels}",
        issue.get("body") or "",
    ]
    for comment in comments:
        parts.append(f"## Comment by {comment['user']['login']} on {comment['created_at'][:10]}")
        parts.append(comment.get("body") or "")
    return issue["html_url"], "\n\n".join(parts)


def _read_stack_question(question_id: str, blocked: Sequence[str]) -> tuple[str, str]:
    base = f"{STACK_API}/questions/{question_id}"
    questions = _json(base, blocked, params=_stack_params(filter="withbody"))["items"]
    if not questions:
        raise SourceError("this Stack Overflow question does not exist")
    question = questions[0]
    answers = _json(
        f"{base}/answers",
        blocked,
        params=_stack_params(filter="withbody", sort="votes", order="desc", pagesize=10),
    )["items"]
    if any("body" not in item for item in [question, *answers]):
        # Seen once in development: the same request returned no bodies for some seconds.
        raise SourceError("Stack Overflow returned this question without its text; retry later")
    page = (
        f"<h1>{question['title']}</h1><p>Question, score {question['score']}.</p>{question['body']}"
    )
    for answer in answers:
        accepted = ", accepted" if answer["is_accepted"] else ""
        page += f"<h2>Answer, score {answer['score']}{accepted}</h2>{answer['body']}"
    document = f"<html><body><article>{page}</article></body></html>"
    return question["link"], extract_text(document.encode(), "text/html")


def _is_pdf(body: bytes, content_type: str) -> bool:
    return body.startswith(b"%PDF") or "pdf" in content_type


def _looks_like_spa_shell(body: bytes) -> bool:
    if len(body) > 200_000:
        return False
    head = body[:50_000].decode("utf-8", errors="replace").lower()
    return any(signal.lower() in head for signal in SPA_SIGNALS)


def _needs_browser_fallback(body: bytes, content_type: str, text: str | None) -> bool:
    """True when static extract failed or only recovered a thin SPA shell."""
    if _is_pdf(body, content_type):
        return False
    if text is None or not text.strip():
        return True
    return _looks_like_spa_shell(body) and len(text.strip()) < SPA_TEXT_THRESHOLD


def fetch_text(
    url: str,
    blocked: Sequence[str] = (),
    *,
    scrape: Scrape | None = None,
) -> tuple[str, str]:
    """Read one public URL. Returns (final URL, readable text).

    When a normal GET yields HTML with no usable article text (empty extract or
    a thin SPA shell), retries once via headless Chromium + Readability.
    """
    if match := GITHUB_ISSUE.match(url):
        return _read_github_issue(*match.groups(), blocked)
    if match := STACK_QUESTION.match(url):
        return _read_stack_question(match[1], blocked)
    final_url, body, content_type = _get(url, blocked)
    if _is_pdf(body, content_type):
        return final_url, extract_text(body, content_type)

    text: str | None
    try:
        text = extract_text(body, content_type)
    except SourceError as exc:
        if "no readable text" not in str(exc):
            raise
        text = None

    if not _needs_browser_fallback(body, content_type, text):
        assert text is not None
        return final_url, text

    scrape_fn = scrape
    if scrape_fn is None:
        from .browser import scrape as scrape_fn

    try:
        return scrape_fn(url, blocked)
    except SourceError as exc:
        detail = str(exc)
        if "static and browser" in detail or "playwright" in detail.lower() or "Chromium" in detail:
            raise
        raise SourceError(f"{detail}; static and browser fetch both failed") from exc


def _normalize_origin_url(url: str) -> str:
    """Conservative URL key for occurrence identity (scheme/host/path; drop fragment)."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    scheme = (parts.scheme or "https").lower()
    host = (parts.hostname or "").lower()
    if not host and "://" not in raw:
        return raw.rstrip("/")
    port = parts.port
    netloc = host
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"
    path = parts.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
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


def _scrub_title(value: str) -> str:
    cleaned = "".join(ch for ch in value if ch == " " or (ord(ch) >= 32 and ch not in "\n\r\t"))
    cleaned = " ".join(cleaned.split())
    if len(cleaned) <= TITLE_MAX_CHARS:
        return cleaned
    return cleaned[: TITLE_MAX_CHARS - 1].rstrip() + "…"


def derive_source_title(
    text: str,
    *,
    kind: str = "web_fetch",
    url: str = "",
    origin: str = "",
) -> str:
    """Best-effort navigation label without a model call (not an authoritative claim)."""
    match = _TITLE_TAG.search(text or "")
    if match:
        candidate = html.unescape(match.group(1))
        if candidate.strip():
            return _scrub_title(candidate)
    md = _MD_HEADING.search(text or "")
    if md and md.group(1).strip():
        return _scrub_title(md.group(1))
    for line in (text or "").splitlines()[:40]:
        stripped = line.strip()
        if 12 <= len(stripped) <= 160 and not stripped.startswith("<"):
            return _scrub_title(stripped)
    label = (url or origin or "").strip()
    if kind == "read_file" and label:
        # Prefer path tail for git/workspace origins.
        tail = label.rsplit(":", 1)[-1] if ":" in label else label
        tail = tail.rstrip("/").rsplit("/", 1)[-1] or tail
        return _scrub_title(tail or label)
    if label:
        path = urlparse(label).path.rstrip("/")
        tail = path.rsplit("/", 1)[-1] if path else label
        return _scrub_title(tail or label)
    return "untitled-source"


class SourceStore:
    """Append-only store: content-addressed text files plus per-origin occurrence records.

    Identical bytes from different URLs share one ``<sha256>.txt`` file but get distinct
    ``source_id`` values so citation provenance stays correct (R05 / NFR-04).
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, dict[str, Any]] = {}  # source_id -> record
        self._by_occurrence: dict[str, str] = {}  # occurrence key -> source_id
        self._by_import: dict[tuple[str, str], str] = {}  # (origin_run, origin_src) -> id
        self._next_id = 1
        self._checked_at: dict[str, str] = {}  # source_id -> last_checked_at

    def add(
        self,
        text: str,
        *,
        kind: str = "web_fetch",
        requested_url: str | None = None,
        final_url: str | None = None,
        origin: str | None = None,
        fetched_at: str | None = None,
        imported_from: dict[str, str] | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Register extracted text under a source occurrence.

        Web fetches pass ``requested_url`` / ``final_url``. Sandbox files pass ``origin``
        (git ``remote@commit:path`` or ``workspace:…``) with ``kind="read_file"``.
        Historical imports may pass ``fetched_at`` (original capture) and ``imported_from``.
        Optional ``title`` is a best-effort navigation label written into index.jsonl.
        """
        if kind not in {"web_fetch", "read_file"}:
            raise ValueError(f"unknown source kind {kind!r}")
        sha256 = hashlib.sha256(text.encode()).hexdigest()
        path = self.root / f"{sha256}.txt"
        if not path.exists():
            path.write_bytes(text.encode())

        if kind == "web_fetch":
            requested = (requested_url or final_url or "").strip()
            final = (final_url or requested_url or "").strip()
            if not final and not requested:
                raise ValueError("web_fetch sources need requested_url or final_url")
            cite_url = final or requested
            occ_key = f"web_fetch\0{_normalize_origin_url(cite_url)}\0{sha256}"
            record_base: dict[str, Any] = {
                "kind": kind,
                "requested_url": requested,
                "final_url": final,
                "url": cite_url,
                "sha256": sha256,
            }
        else:
            label = (origin or "").strip()
            if not label:
                raise ValueError("read_file sources need origin")
            occ_key = f"read_file\0{label}\0{sha256}"
            record_base = {
                "kind": kind,
                "requested_url": "",
                "final_url": "",
                "url": label,
                "sha256": sha256,
            }

        if imported_from:
            origin_run = str(imported_from.get("run_id") or "").strip()
            origin_src = str(imported_from.get("source_id") or "").strip()
            if not origin_run or not origin_src:
                raise ValueError("imported_from needs run_id and source_id")
            lineage_key = (origin_run, origin_src)
            if lineage_key in self._by_import:
                return self.records[self._by_import[lineage_key]]
        else:
            lineage_key = None

        if occ_key in self._by_occurrence and lineage_key is None:
            return self.records[self._by_occurrence[occ_key]]

        source_id = f"src_{self._next_id:06d}"
        self._next_id += 1
        capture = fetched_at or datetime.now(UTC).isoformat(timespec="seconds")
        label_title = _scrub_title(title) if isinstance(title, str) and title.strip() else ""
        if not label_title:
            label_title = derive_source_title(
                text,
                kind=kind,
                url=str(record_base.get("url") or ""),
                origin=str(origin or record_base.get("url") or ""),
            )
        record: dict[str, Any] = {
            "source_id": source_id,
            **record_base,
            "fetched_at": capture,
            "title": label_title,
        }
        if imported_from and lineage_key is not None:
            record["imported_from"] = {
                "run_id": lineage_key[0],
                "source_id": lineage_key[1],
            }
            record["imported_at"] = datetime.now(UTC).isoformat(timespec="seconds")
            self._by_import[lineage_key] = source_id
        with (self.root / "index.jsonl").open("a") as index:
            index.write(json.dumps(record) + "\n")
        self.records[source_id] = record
        self._by_occurrence[occ_key] = source_id
        return record

    def note_checked(self, source_id: str, checked_at: str | None = None) -> None:
        """Record a freshness check without rewriting ``fetched_at`` / capture time."""
        if source_id not in self.records:
            raise KeyError(source_id)
        stamp = checked_at or datetime.now(UTC).isoformat(timespec="seconds")
        self._checked_at[source_id] = stamp
        self.records[source_id]["last_checked_at"] = stamp
        # Append a check event line (does not create a new source_id).
        event = {
            "event": "checked",
            "source_id": source_id,
            "checked_at": stamp,
            "sha256": self.records[source_id]["sha256"],
        }
        with (self.root / "checks.jsonl").open("a") as handle:
            handle.write(json.dumps(event) + "\n")

    def get(self, source_id: str) -> dict[str, Any] | None:
        return self.records.get(source_id)

    def import_snapshot(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Register a verified historical snapshot under a new active-run source_id."""
        text = snapshot.get("text")
        sha256 = str(snapshot.get("content_sha256") or snapshot.get("sha256") or "")
        if not isinstance(text, str) or not text:
            raise SourceError("snapshot text is missing")
        if hashlib.sha256(text.encode()).hexdigest() != sha256:
            raise SourceError("snapshot text does not match content_sha256")
        kind = str(snapshot.get("kind") or "web_fetch")
        origin_run = str(snapshot.get("run_id") or "")
        origin_src = str(snapshot.get("source_id") or "")
        imported_from = {"run_id": origin_run, "source_id": origin_src} if origin_run else None
        title = snapshot.get("title")
        title_arg = str(title) if isinstance(title, str) and title.strip() else None
        if kind == "read_file":
            return self.add(
                text,
                kind="read_file",
                origin=str(snapshot.get("url") or snapshot.get("origin_url") or ""),
                fetched_at=str(snapshot.get("captured_at") or snapshot.get("fetched_at") or ""),
                imported_from=imported_from,
                title=title_arg,
            )
        return self.add(
            text,
            kind="web_fetch",
            requested_url=str(snapshot.get("requested_url") or snapshot.get("url") or ""),
            final_url=str(snapshot.get("final_url") or snapshot.get("url") or ""),
            fetched_at=str(snapshot.get("captured_at") or snapshot.get("fetched_at") or ""),
            imported_from=imported_from,
            title=title_arg,
        )


def read_source(root: Path, sha256: str) -> str:
    """Stored text of a source, refused if the file no longer matches its hash."""
    data = (root / f"{sha256}.txt").read_bytes()  # bytes: text mode would rewrite \r\n
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SourceError(f"stored source {sha256[:12]} does not match its SHA-256")
    return data.decode()
