"""Offline tests of the API-backed sources: `_json` is replaced by canned API replies."""

from __future__ import annotations

import pytest

from search_agent import sources
from search_agent.sources import SourceError, fetch_text, reject_interception, search

ISSUE = {
    "title": "WAL checksum mismatch after crash",
    "state": "closed",
    "comments": 1,
    "html_url": "https://github.com/acme/db/issues/7",
    "user": {"login": "ann"},
    "created_at": "2025-03-01T10:00:00Z",
    "labels": [{"name": "bug"}],
    "body": "Recovery stops at frame 12.",
}
COMMENT = {"user": {"login": "bo"}, "created_at": "2025-03-02T09:00:00Z", "body": "Fixed in 1.4."}
QUESTION = {
    "title": "Why does my WAL file never shrink?",
    "link": "https://stackoverflow.com/questions/42/why",
    "score": 4,
    "answer_count": 1,
    "accepted_answer_id": 43,
    "tags": ["sqlite", "wal"],
    "body": "<p>The file grows.</p><pre><code>PRAGMA wal_checkpoint;\n</code></pre>",
}
ANSWER = {"score": 6, "is_accepted": True, "body": "<p>A reader holds the snapshot open.</p>"}


@pytest.fixture
def api(monkeypatch):
    replies: dict[str, object] = {}
    calls: list[tuple[str, dict]] = []

    def fake_json(url, blocked=(), **kwargs):
        calls.append((url, kwargs.get("params") or {}))
        return replies[url]

    monkeypatch.setattr(sources, "_json", fake_json)
    return replies, calls


def test_a_github_issue_is_read_with_its_comments(api):
    replies, _ = api
    base = "https://api.github.com/repos/acme/db/issues/7"
    replies[base], replies[base + "/comments"] = ISSUE, [COMMENT]
    url, text = fetch_text("https://github.com/acme/db/issues/7#issuecomment-1")
    assert url == ISSUE["html_url"]
    assert text.startswith(
        "# WAL checksum mismatch after crash\n\nclosed, opened by ann on 2025-03-01"
    )
    assert "labels: bug" in text and "Recovery stops at frame 12." in text
    assert text.endswith("## Comment by bo on 2025-03-02\n\nFixed in 1.4.")


def test_a_stack_overflow_question_is_read_with_its_answers_and_code(api):
    replies, _ = api
    base = "https://api.stackexchange.com/2.3/questions/42"
    replies[base], replies[base + "/answers"] = {"items": [QUESTION]}, {"items": [ANSWER]}
    url, text = fetch_text("https://stackoverflow.com/questions/42/why-does-my-wal")
    assert url == QUESTION["link"]
    lines = text.splitlines()
    assert lines[0] == QUESTION["title"] and "PRAGMA wal_checkpoint;" in lines
    assert lines.index("Answer, score 6, accepted") < lines.index(
        "A reader holds the snapshot open."
    )


def test_a_question_returned_without_text_is_an_error(api):
    replies, _ = api
    base = "https://api.stackexchange.com/2.3/questions/42"
    replies[base] = {"items": [{k: v for k, v in QUESTION.items() if k != "body"}]}
    replies[base + "/answers"] = {"items": []}
    with pytest.raises(SourceError, match="without its text"):
        fetch_text("https://stackoverflow.com/q/42")


def test_each_search_source_returns_the_same_hit_shape(api, monkeypatch):
    replies, calls = api
    replies["https://api.github.com/search/issues"] = {"items": [ISSUE]}
    replies["https://api.stackexchange.com/2.3/search/advanced"] = {"items": [QUESTION]}
    replies["https://api.openalex.org/works"] = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "doi": "https://doi.org/10.1/x",
                "title": "ARIES",
                "publication_year": 1992,
                "cited_by_count": 9,
                "open_access": {"oa_url": None},
                "abstract_inverted_index": {"recovery": [1], "A": [0], "method": [2]},
            }
        ]
    }
    monkeypatch.setenv("SEARXNG_URL", "http://127.0.0.1:8080")
    monkeypatch.setattr(
        sources,
        "_searxng_search",
        lambda query, limit: [("WAL docs", "https://sqlite.org/wal.html", "header is 32 bytes")],
    )
    issue = search("repo:acme/db wal", "github_issues")[0]
    question = search("wal shrink", "stackoverflow")[0]
    paper = search("aries", "academic")[0]
    web = search("sqlite wal", "web")[0]
    assert issue == {
        "title": ISSUE["title"],
        "url": ISSUE["html_url"],
        "snippet": "closed, 1 comments. Recovery stops at frame 12.",
    }
    assert question["url"] == QUESTION["link"]
    assert question["snippet"] == "score 4, 1 answers, one accepted, tags: sqlite wal"
    assert paper["url"] == "https://doi.org/10.1/x"
    assert paper["snippet"] == "1992, cited by 9. A recovery method"
    assert web == {
        "title": "WAL docs",
        "url": "https://sqlite.org/wal.html",
        "snippet": "header is 32 bytes",
    }
    assert calls[0][1]["q"] == "repo:acme/db wal" and calls[1][1]["site"] == "stackoverflow"
    with pytest.raises(SourceError, match="source must be one of"):
        search("x", "bing")


def test_web_search_requires_searxng_url(monkeypatch):
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    with pytest.raises(SourceError, match="SEARXNG_URL is not set"):
        search("sqlite", "web")


def test_searxng_maps_json_results(monkeypatch):
    monkeypatch.setenv("SEARXNG_URL", "http://127.0.0.1:8080")

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "results": [
                    {
                        "title": "SQLite WAL",
                        "url": "https://sqlite.org/wal.html",
                        "content": "The WAL header is 32 bytes.",
                    },
                    {"title": "No URL", "content": "skip"},
                    {
                        "title": "Second",
                        "url": "https://example.com/two",
                        "content": "",
                    },
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            assert url == "http://127.0.0.1:8080/search"
            assert params == {"q": "wal", "format": "json"}
            return FakeResponse()

    monkeypatch.setattr(sources.httpx, "Client", FakeClient)
    hits = search("wal", "web", limit=8)
    assert hits == [
        {
            "title": "SQLite WAL",
            "url": "https://sqlite.org/wal.html",
            "snippet": "The WAL header is 32 bytes.",
        },
        {"title": "Second", "url": "https://example.com/two", "snippet": "Second"},
    ]


def test_searxng_empty_results(monkeypatch):
    monkeypatch.setenv("SEARXNG_URL", "http://127.0.0.1:8080")

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"results": []}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            return FakeResponse()

    monkeypatch.setattr(sources.httpx, "Client", FakeClient)
    assert search("nothing", "web") == []


@pytest.mark.parametrize(
    ("url", "body"),
    [
        ("https://example.org/a", b"<html><head><title>HIS Proxy Notification</title></head>"),
        ("https://example.org/a", b"<html><head><TITLE> Just a moment...</TITLE></head>"),
        ("https://example.org/a", b"<title>Access Denied</title>"),
        ("https://proxy.corp/proxycontrolwarn/123?u=x", b"<html><body>continue?</body></html>"),
    ],
)
def test_proxy_and_bot_wall_pages_are_refused(url, body):
    with pytest.raises(SourceError, match="proxy or access-control page"):
        reject_interception(url, body)


def test_a_real_page_that_discusses_access_denied_is_not_refused():
    body = b"<html><head><title>Fixing 403 errors</title></head><body>Access Denied</body></html>"
    reject_interception("https://example.org/docs/proxycontrolwarn/", body)
