"""Headless Chromium fallback when a static GET yields no readable HTML text.

Lazy browser (Perplexica-style): launch on first scrape, refcount pages, close
after idle. Readability extracts article text; captcha/interception pages are
refused and never stored as evidence.
"""

from __future__ import annotations

import atexit
import contextlib
import threading
from collections.abc import Sequence
from typing import Any

from .sources import SourceError, _check_public, reject_interception

NAVIGATION_TIMEOUT_MS = 20_000
LOAD_WAIT_MS = 5_000
SETTLE_MS = 500
IDLE_KILL_SECONDS = 30
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
)

_lock = threading.Lock()
_playwright: Any = None
_browser: Any = None
_users = 0
_idle_timer: threading.Timer | None = None


def _cancel_idle() -> None:
    global _idle_timer
    if _idle_timer is not None:
        _idle_timer.cancel()
        _idle_timer = None


def _schedule_idle_kill() -> None:
    global _idle_timer
    _cancel_idle()

    def kill() -> None:
        with _lock:
            if _users == 0:
                _shutdown_unlocked()

    _idle_timer = threading.Timer(IDLE_KILL_SECONDS, kill)
    _idle_timer.daemon = True
    _idle_timer.start()


def _shutdown_unlocked() -> None:
    global _playwright, _browser
    _cancel_idle()
    if _browser is not None:
        with contextlib.suppress(Exception):
            _browser.close()
        _browser = None
    if _playwright is not None:
        with contextlib.suppress(Exception):
            _playwright.stop()
        _playwright = None


def shutdown_browser() -> None:
    """Close the shared browser if it is idle. Safe to call at process exit."""
    with _lock:
        if _users == 0:
            _shutdown_unlocked()


atexit.register(shutdown_browser)


def _ensure_browser() -> Any:
    global _playwright, _browser
    if _browser is not None:
        return _browser
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SourceError(
            "playwright is not installed; uv pip install playwright && "
            "playwright install chromium"
        ) from exc
    try:
        _playwright = sync_playwright().start()
        _browser = _playwright.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--disable-blink-features=AutomationControlled",
            ],
        )
    except Exception as exc:
        _shutdown_unlocked()
        raise SourceError(
            "Chromium failed to start; run `playwright install chromium` "
            f"({type(exc).__name__})"
        ) from exc
    return _browser


def _readability_text(html: str) -> str:
    from readability import Document

    document = Document(html)
    title = (document.short_title() or document.title() or "").strip()
    summary_html = document.summary(html_partial=True)
    try:
        from lxml import html as lxml_html

        root = lxml_html.fromstring(summary_html)
        body = root.text_content()
    except Exception:
        body = summary_html
    text = "\n".join(line.strip() for line in body.splitlines() if line.strip())
    if title:
        return f"# {title}\n\n{text}" if text else f"# {title}"
    return text


def scrape(url: str, blocked: Sequence[str] = ()) -> tuple[str, str]:
    """Load `url` in Chromium and return (final_url, readability text)."""
    global _users
    _check_public(url, blocked)
    with _lock:
        _cancel_idle()
        browser = _ensure_browser()
        _users += 1
    context = None
    try:
        context = browser.new_context(user_agent=USER_AGENT)
        context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', { get: () => undefined });"
        )
        page = context.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=NAVIGATION_TIMEOUT_MS)
        except Exception as exc:
            raise SourceError(
                f"Chromium navigation failed ({type(exc).__name__}); "
                "static and browser fetch both failed"
            ) from exc
        with contextlib.suppress(Exception):
            page.wait_for_load_state("load", timeout=LOAD_WAIT_MS)
        page.wait_for_timeout(SETTLE_MS)
        final_url = page.url
        _check_public(final_url, blocked)
        html = page.content()
        reject_interception(final_url, html.encode("utf-8", errors="replace"))
        text = _readability_text(html)
        if not text.strip():
            raise SourceError(
                "Chromium loaded the page but found no readable text; "
                "static and browser fetch both failed"
            )
        return final_url, text
    finally:
        if context is not None:
            with contextlib.suppress(Exception):
                context.close()
        with _lock:
            _users = max(0, _users - 1)
            if _users == 0:
                _schedule_idle_kill()
