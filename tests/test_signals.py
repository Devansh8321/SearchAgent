"""Unit tests for lexical/source annotations and run-scoped URL history."""

from __future__ import annotations

from search_agent.signals import (
    RunURLTracker,
    classify_source_type,
    lexical_overlap,
    normalize_url,
)


def test_lexical_overlap_prefers_identifiers_and_lists_matched_terms():
    score, matched = lexical_overlap(
        "ProcessGroupNCCL watchdog timeout",
        "ProcessGroupNCCL reports a watchdog timeout",
        "Training hangs when one worker exits.",
    )
    assert "ProcessGroupNCCL" in matched and "watchdog" in matched
    assert 0.0 < score <= 1.0


def test_lexical_is_heuristic_not_a_filter_for_low_overlap():
    score, matched = lexical_overlap(
        "kubernetes networking overlay",
        "Obscure CNI race with exact errno EADDRINUSE on restart",
        "kernel log only",
    )
    assert score < 0.5
    assert isinstance(matched, list)


def test_source_classification():
    assert (
        classify_source_type(
            "https://github.com/pytorch/pytorch/issues/123", "github_issues"
        )
        == "github_issue"
    )
    assert (
        classify_source_type(
            "https://stackoverflow.com/questions/1/nccl", "stackoverflow"
        )
        == "stackoverflow"
    )
    assert classify_source_type("https://arxiv.org/abs/1234.5678", "academic") == "academic"
    assert classify_source_type("https://docs.python.org/3/library/asyncio.html", "web") == (
        "official_docs"
    )
    assert classify_source_type("https://example.org/blog/post", "web") == "web"


def test_normalize_url_drops_fragment_and_tracking():
    assert normalize_url("https://Example.com/a/b/?utm_source=x#frag") == (
        "https://example.com/a/b"
    )


def test_seen_before_uses_pre_batch_snapshot():
    tracker = RunURLTracker()
    url = "https://github.com/org/repo/issues/1"
    first = tracker.annotate_search(
        [
            {"title": "A", "url": url, "snippet": "one"},
            {"title": "A again", "url": url, "snippet": "dup in batch"},
        ],
        query="hang",
        provider="github_issues",
    )
    assert [h["signals"]["seen_before"] for h in first] == [False, False]
    second = tracker.annotate_search(
        [{"title": "A", "url": url, "snippet": "later search"}],
        query="hang",
        provider="github_issues",
    )
    assert second[0]["signals"]["seen_before"] is True


def test_already_fetched_only_after_mark_web_fetched():
    tracker = RunURLTracker()
    url = "https://example.org/page"
    before = tracker.annotate_search(
        [{"title": "p", "url": url, "snippet": "s"}], query="page", provider="web"
    )
    assert before[0]["signals"]["already_fetched"] is False
    tracker.mark_web_fetched(url)
    after = tracker.annotate_search(
        [{"title": "p", "url": url, "snippet": "s"}], query="page", provider="web"
    )
    assert after[0]["signals"]["already_fetched"] is True


def test_similar_titles_different_urls_are_independent():
    tracker = RunURLTracker()
    a = "https://example.org/a"
    b = "https://example.org/b"
    tracker.annotate_search(
        [{"title": "Same title", "url": a, "snippet": "x"}],
        query="x",
        provider="web",
    )
    tracker.mark_web_fetched(a)
    later = tracker.annotate_search(
        [{"title": "Same title", "url": b, "snippet": "x"}],
        query="x",
        provider="web",
    )
    assert later[0]["signals"]["seen_before"] is False
    assert later[0]["signals"]["already_fetched"] is False


def test_provider_order_preserved():
    tracker = RunURLTracker()
    hits = [
        {"title": "survey", "url": "https://example.org/survey", "snippet": "overview"},
        {
            "title": "NCCL hang",
            "url": "https://github.com/org/repo/issues/9",
            "snippet": "watchdog",
        },
    ]
    out = tracker.annotate_search(hits, query="NCCL watchdog", provider="web")
    assert [h["url"] for h in out] == [h["url"] for h in hits]
    assert out[1]["signals"]["source_type"] == "github_issue"
    assert out[1]["signals"]["lexical_relevance"] >= out[0]["signals"]["lexical_relevance"]


def test_direct_fetch_does_not_set_seen_before():
    """seen_before means earlier search, not web_fetch alone (R13)."""
    tracker = RunURLTracker()
    url = "https://example.org/direct"
    tracker.mark_web_fetched(url)
    first_search = tracker.annotate_search(
        [{"title": "d", "url": url, "snippet": "s"}],
        query="direct",
        provider="web",
    )
    assert first_search[0]["signals"]["seen_before"] is False
    assert first_search[0]["signals"]["already_fetched"] is True
    second = tracker.annotate_search(
        [{"title": "d", "url": url, "snippet": "s"}],
        query="direct",
        provider="web",
    )
    assert second[0]["signals"]["seen_before"] is True
    assert second[0]["signals"]["already_fetched"] is True
