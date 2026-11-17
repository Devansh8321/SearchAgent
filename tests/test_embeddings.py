"""Unit tests for cosine similarity and optional semantic search annotations."""

from __future__ import annotations

import math

from search_agent.embeddings import cosine_similarity, semantic_scores
from search_agent.signals import RunURLTracker


class FakeEmbedder:
    """Maps fixed strings to 2-D unit vectors for deterministic tests."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = table

    def embed(self, texts):
        out = []
        for text in texts:
            vec = self.table.get(text)
            if vec is None:
                # Unknown text → orthogonal-ish default
                out.append([0.0, 1.0])
            else:
                out.append(list(vec))
        return out


def test_cosine_similarity_identical_and_orthogonal():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0])) < 1e-9
    assert cosine_similarity([], [1.0]) == 0.0


def test_semantic_scores_query_vs_title_snippet():
    query = "NCCL timeout"
    issue = ("NCCL watchdog deadlock issue", "hang after rank death")
    survey = ("Distributed training overview", "survey of methods")
    # query and issue aligned on x-axis; survey on y-axis
    embedder = FakeEmbedder(
        {
            query: [1.0, 0.0],
            f"{issue[0]}\n{issue[1]}": [0.9, 0.1],
            f"{survey[0]}\n{survey[1]}": [0.0, 1.0],
        }
    )
    scores = semantic_scores(query, [issue, survey], embedder)
    assert scores[0] is not None and scores[1] is not None
    assert scores[0] > scores[1]


def test_annotate_search_adds_semantic_without_reordering_or_dropping():
    tracker = RunURLTracker()
    hits = [
        {
            "title": "Distributed training overview",
            "url": "https://example.org/survey",
            "snippet": "survey of methods",
        },
        {
            "title": "NCCL watchdog deadlock issue",
            "url": "https://github.com/org/repo/issues/1",
            "snippet": "hang after rank death",
        },
    ]
    query = "NCCL timeout"
    embedder = FakeEmbedder(
        {
            query: [1.0, 0.0],
            "Distributed training overview\nsurvey of methods": [1.0, 0.0],
            "NCCL watchdog deadlock issue\nhang after rank death": [0.5, 0.5],
        }
    )
    out = tracker.annotate_search(hits, query=query, provider="web", embedder=embedder)
    assert [h["url"] for h in out] == [h["url"] for h in hits]
    assert len(out) == 2
    assert "semantic_relevance" in out[0]["signals"]
    assert out[0]["signals"]["semantic_relevance"] >= out[1]["signals"]["semantic_relevance"]
    # High semantic on survey must not remove the lower-scoring issue
    assert out[1]["signals"]["source_type"] == "github_issue"


def test_annotate_search_omits_semantic_without_embedder():
    tracker = RunURLTracker()
    out = tracker.annotate_search(
        [{"title": "t", "url": "https://example.org/a", "snippet": "s"}],
        query="q",
        provider="web",
        embedder=None,
    )
    assert "semantic_relevance" not in out[0]["signals"]


def test_embedder_failure_omits_semantic_field():
    class Boom:
        def embed(self, texts):
            raise RuntimeError("no gpu")

    tracker = RunURLTracker()
    out = tracker.annotate_search(
        [{"title": "t", "url": "https://example.org/a", "snippet": "s"}],
        query="q",
        provider="web",
        embedder=Boom(),
    )
    assert "semantic_relevance" not in out[0]["signals"]
    assert len(out) == 1


def test_cosine_matches_normalized_dot_product():
    a = [3.0, 4.0]
    b = [4.0, 3.0]
    expected = (3 * 4 + 4 * 3) / (5.0 * 5.0)
    assert math.isclose(cosine_similarity(a, b), expected)


def test_caching_embedder_batches_only_misses():
    from search_agent.embeddings import CachingEmbedder

    class Counting(FakeEmbedder):
        def __init__(self):
            super().__init__(
                {
                    "q": [1.0, 0.0],
                    "a\nb": [0.0, 1.0],
                    "c\nd": [1.0, 1.0],
                }
            )
            self.calls: list[list[str]] = []

        def embed(self, texts):
            self.calls.append(list(texts))
            return super().embed(texts)

    inner = Counting()
    cached = CachingEmbedder(inner)
    first = cached.embed(["q", "a\nb"])
    second = cached.embed(["q", "a\nb", "c\nd"])
    assert first[0] == [1.0, 0.0]
    assert len(inner.calls) == 2
    assert inner.calls[0] == ["q", "a\nb"]
    assert inner.calls[1] == ["c\nd"]  # only the miss
    assert second[0] == first[0] and second[1] == first[1]
    assert cached.hits >= 2 and cached.misses >= 3


def test_caching_embedder_failure_propagates_for_omit_path():
    from search_agent.embeddings import CachingEmbedder, semantic_scores

    class Boom:
        def embed(self, texts):
            raise RuntimeError("boom")

    scores = semantic_scores("q", [("t", "s")], CachingEmbedder(Boom()))
    assert scores == [None]
