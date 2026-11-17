"""Unit tests for the Chromium fetch fallback (mocked scrape; optional live marker)."""

from __future__ import annotations

import pytest

from search_agent import browser, sources
from search_agent.sources import SourceError, SourceStore, fetch_text

EMPTY_HTML = b"<html><head><title>App</title></head><body><div id='root'></div></body></html>"
SPA_SHELL = (
    b"<html><head><script id='__NEXT_DATA__' type='application/json'>{}</script></head>"
    b"<body><div id='root'></div><noscript>Please enable JavaScript</noscript>"
    b"<nav>Home About</nav></body></html>"
)
ARTICLE_HTML = (
    b"<html><body><article><h1>WAL</h1>"
    + b"<p>The write-ahead log header is thirty-two bytes long.</p>" * 20
    + b"</article></body></html>"
)
CAPTCHA_HTML = b"<html><head><title>Just a moment...</title></head><body>cf</body></html>"


def _fake_get(body: bytes, content_type: str = "text/html", final: str = "https://example.org/p"):
    def get(url, blocked=(), **kwargs):
        return final, body, content_type

    return get


def test_empty_html_invokes_scrape_and_stores_text(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "_get", _fake_get(EMPTY_HTML))
    calls: list[tuple[str, tuple]] = []

    def scrape(url, blocked=()):
        calls.append((url, tuple(blocked)))
        return "https://example.org/p", "Recovered article from Chromium."

    url, text = fetch_text("https://example.org/p", scrape=scrape)
    assert calls == [("https://example.org/p", ())]
    assert text == "Recovered article from Chromium."
    record = SourceStore(tmp_path).add(
        text, kind="web_fetch", requested_url="https://example.org/p", final_url=url
    )
    assert "Recovered article" in (tmp_path / f"{record['sha256']}.txt").read_text()


def test_spa_shell_with_thin_extract_invokes_scrape(monkeypatch):
    monkeypatch.setattr(sources, "_get", _fake_get(SPA_SHELL))
    monkeypatch.setattr(sources, "extract_text", lambda body, ct: "Home About")
    called = {"n": 0}

    def scrape(url, blocked=()):
        called["n"] += 1
        return url, "Full SPA article text after render."

    _, text = fetch_text("https://example.org/app", scrape=scrape)
    assert called["n"] == 1
    assert text.startswith("Full SPA")


def test_rich_html_does_not_call_scrape(monkeypatch):
    monkeypatch.setattr(sources, "_get", _fake_get(ARTICLE_HTML))

    def scrape(url, blocked=()):
        raise AssertionError("scrape must not run when static extract succeeds")

    _, text = fetch_text("https://example.org/wal", scrape=scrape)
    assert "thirty-two bytes" in text


def test_pdf_never_calls_scrape(monkeypatch):
    pdf = b"%PDF-1.4 fake"
    monkeypatch.setattr(sources, "_get", _fake_get(pdf, "application/pdf"))
    monkeypatch.setattr(sources, "extract_text", lambda body, ct: "PDF page text")

    def scrape(url, blocked=()):
        raise AssertionError("PDF must not use Chromium")

    _, text = fetch_text("https://example.org/a.pdf", scrape=scrape)
    assert text == "PDF page text"


def test_github_and_stackoverflow_never_call_scrape(monkeypatch):
    called = {"n": 0}

    def scrape(url, blocked=()):
        called["n"] += 1
        raise AssertionError("API readers must not use Chromium")

    monkeypatch.setattr(
        sources,
        "_read_github_issue",
        lambda *a, **k: ("https://github.com/acme/db/issues/7", "issue body"),
    )
    monkeypatch.setattr(
        sources,
        "_read_stack_question",
        lambda *a, **k: ("https://stackoverflow.com/questions/1", "so body"),
    )
    assert fetch_text("https://github.com/acme/db/issues/7", scrape=scrape)[1] == "issue body"
    assert fetch_text("https://stackoverflow.com/questions/1/x", scrape=scrape)[1] == "so body"
    assert called["n"] == 0


def test_scrape_interception_raises_and_does_not_store(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "_get", _fake_get(EMPTY_HTML))

    def scrape(url, blocked=()):
        from search_agent.sources import reject_interception

        reject_interception(url, CAPTCHA_HTML)
        return url, "should not reach"

    store = SourceStore(tmp_path)
    with pytest.raises(SourceError, match="static and browser fetch both failed"):
        url, text = fetch_text("https://example.org/wall", scrape=scrape)
        store.add(text, kind="web_fetch", requested_url=url, final_url=url)
    assert list(tmp_path.glob("*.txt")) == []


def test_scrape_timeout_is_actionable_source_error(monkeypatch):
    monkeypatch.setattr(sources, "_get", _fake_get(EMPTY_HTML))

    def scrape(url, blocked=()):
        raise SourceError(
            "Chromium navigation failed (TimeoutError); static and browser fetch both failed"
        )

    with pytest.raises(SourceError, match="static and browser fetch both failed"):
        fetch_text("https://example.org/slow", scrape=scrape)


def test_missing_playwright_message(monkeypatch):
    monkeypatch.setattr(browser, "_browser", None)
    monkeypatch.setattr(browser, "_playwright", None)

    import sys
    import types

    boom = types.ModuleType("playwright")

    def fail_getattr(name):
        raise ImportError("No module named 'playwright'")

    boom.__getattr__ = fail_getattr  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "playwright", boom)
    monkeypatch.delitem(sys.modules, "playwright.sync_api", raising=False)

    with pytest.raises(SourceError, match="playwright"):
        browser._ensure_browser()


@pytest.mark.playwright
def test_live_chromium_readability_roundtrip():
    """Optional: needs `playwright install chromium`. Skipped unless -m playwright."""
    try:
        final, text = browser.scrape("https://example.com/")
    except SourceError as exc:
        pytest.skip(str(exc))
    finally:
        browser.shutdown_browser()
    assert final.startswith("http")
    assert len(text.strip()) > 20
