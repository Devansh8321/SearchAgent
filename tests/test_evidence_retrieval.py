"""Slice D: FAISS rebuild, retrieval modes, hybrid RRF, lexical fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent import CampaignCatalog, research
from search_agent.evidence_retrieval import (
    reciprocal_rank_fusion,
    resolve_evidence_retrieval,
)
from search_agent.sources import SourceError
from tests.test_agent import ScriptedModel
from tests.test_campaign import NCCL_PAGE, _attach_text_run, _seed_run_a
from tests.test_embeddings import FakeEmbedder


WATCHDOG_TEXT = NCCL_PAGE
PARAPHRASE_QUERY = "distributed training hang when one GPU rank dies during allreduce"
EXACT_ID_QUERY = "ProcessGroupNCCL watchdog fired after 600000 ms"


def _unit(x: float, y: float) -> list[float]:
    return [x, y]


def test_resolve_evidence_retrieval_default_and_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SEARCH_AGENT_EVIDENCE_RETRIEVAL", raising=False)
    assert resolve_evidence_retrieval(None) == "hybrid"
    monkeypatch.setenv("SEARCH_AGENT_EVIDENCE_RETRIEVAL", "lexical")
    assert resolve_evidence_retrieval(None) == "lexical"
    assert resolve_evidence_retrieval("semantic") == "semantic"
    with pytest.raises(ValueError, match="unknown evidence retrieval"):
        resolve_evidence_retrieval("bm25-only")


def test_reciprocal_rank_fusion_prefers_shared_top():
    # b is rank-1 in both lists → highest RRF; a is 2+3.
    fused = reciprocal_rank_fusion([["b", "a", "c"], ["b", "d", "a"]])
    assert fused[0] == "b"
    assert "a" in fused[:3]


def test_rebuild_semantic_hit_resolves_sha_and_offsets(tmp_path: Path):
    with CampaignCatalog(tmp_path / "campaigns") as catalog:
        sid = _attach_text_run(
            catalog,
            tmp_path,
            "run-a",
            WATCHDOG_TEXT,
            "https://github.com/ex/repo/issues/1",
        )
        passages = catalog.list_campaign_passages("nccl")
        assert passages
        table = {p["content"]: _unit(1.0, 0.0) for p in passages}
        table[PARAPHRASE_QUERY] = _unit(1.0, 0.0)
        embedder = FakeEmbedder(table)
        manifest = catalog.rebuild_semantic_index("nccl", embedder, model_name="fake")
        assert manifest["ntotal"] == len(passages)
        assert manifest["index_version"] == 1
        hits = catalog.search_semantic(
            "nccl", PARAPHRASE_QUERY, embedder=embedder, top_k=3
        )
        assert hits
        hit = hits[0]
        assert hit["original_run_id"] == "run-a"
        assert hit["original_source_id"] == sid
        assert hit["content_sha256"] == passages[0]["content_sha256"]
        assert hit["start_line"] == passages[0]["start_line"]
        assert hit["end_line"] == passages[0]["end_line"]
        assert "watchdog" in hit["content"].lower()


def test_semantic_rejects_mismatched_faiss_manifest(tmp_path: Path):
    with CampaignCatalog(tmp_path / "campaigns") as catalog:
        _attach_text_run(
            catalog,
            tmp_path,
            "run-a",
            WATCHDOG_TEXT,
            "https://github.com/ex/repo/issues/1",
        )
        passages = catalog.list_campaign_passages("nccl")
        embedder = FakeEmbedder({p["content"]: _unit(1.0, 0.0) for p in passages})
        catalog.rebuild_semantic_index("nccl", embedder)
        # Tamper manifest ntotal.
        path = catalog._manifest_path("nccl")
        data = json.loads(path.read_text())
        data["ntotal"] = int(data["ntotal"]) + 1
        path.write_text(json.dumps(data))
        with pytest.raises(SourceError, match="mismatch"):
            catalog.load_semantic_index("nccl")


def test_semantic_empty_other_campaign(tmp_path: Path):
    with CampaignCatalog(tmp_path / "campaigns") as catalog:
        _attach_text_run(
            catalog,
            tmp_path,
            "run-a",
            WATCHDOG_TEXT,
            "https://github.com/ex/repo/issues/1",
        )
        passages = catalog.list_campaign_passages("nccl")
        embedder = FakeEmbedder({p["content"]: _unit(1.0, 0.0) for p in passages})
        catalog.rebuild_semantic_index("nccl", embedder)
        catalog.create_campaign("other")
        with pytest.raises(SourceError, match="no semantic index"):
            catalog.search_semantic("other", "watchdog", embedder=embedder)


def test_rebuild_remaps_after_new_attach(tmp_path: Path):
    with CampaignCatalog(tmp_path / "campaigns") as catalog:
        _attach_text_run(
            catalog,
            tmp_path,
            "run-a",
            "first document about alpha topic only.\n",
            "https://example.org/a",
        )
        _attach_text_run(
            catalog,
            tmp_path,
            "run-b",
            "second document about beta topic only.\n",
            "https://example.org/b",
        )
        passages = catalog.list_campaign_passages("nccl")
        table = {
            p["content"]: _unit(1.0, 0.0) if "alpha" in p["content"] else _unit(0.0, 1.0)
            for p in passages
        }
        table["alpha"] = _unit(1.0, 0.0)
        table["beta"] = _unit(0.0, 1.0)
        embedder = FakeEmbedder(table)
        first = catalog.rebuild_semantic_index("nccl", embedder)
        assert first["ntotal"] == 2
        hits_a = catalog.search_semantic("nccl", "alpha", embedder=embedder, top_k=1)
        assert hits_a[0]["original_run_id"] == "run-a"
        # Re-attach after adding a third run remaps positions.
        _attach_text_run(
            catalog,
            tmp_path,
            "run-c",
            "third document about gamma topic only.\n",
            "https://example.org/c",
        )
        passages2 = catalog.list_campaign_passages("nccl")
        table2 = {
            p["content"]: (
                _unit(1.0, 0.0)
                if "gamma" in p["content"]
                else _unit(0.0, 1.0)
            )
            for p in passages2
        }
        table2["gamma"] = _unit(1.0, 0.0)
        embedder2 = FakeEmbedder(table2)
        second = catalog.rebuild_semantic_index("nccl", embedder2)
        assert second["ntotal"] == 3
        hits_g = catalog.search_semantic("nccl", "gamma", embedder=embedder2, top_k=1)
        assert hits_g[0]["original_run_id"] == "run-c"


def test_modes_lexical_exact_semantic_paraphrase_hybrid(tmp_path: Path):
    with CampaignCatalog(tmp_path / "campaigns") as catalog:
        _attach_text_run(
            catalog,
            tmp_path,
            "run-a",
            WATCHDOG_TEXT,
            "https://github.com/ex/repo/issues/1",
        )
        _attach_text_run(
            catalog,
            tmp_path,
            "run-noise",
            "Unrelated notes about gardening and soil moisture sensors.\n",
            "https://example.org/garden",
        )
        passages = catalog.list_campaign_passages("nccl")
        table = {}
        for p in passages:
            if "watchdog" in p["content"].lower() or "nccl" in p["content"].lower():
                table[p["content"]] = _unit(1.0, 0.0)
            else:
                table[p["content"]] = _unit(0.0, 1.0)
        table[PARAPHRASE_QUERY] = _unit(0.95, 0.05)
        table[EXACT_ID_QUERY] = _unit(0.2, 0.8)  # not aligned for semantic
        embedder = FakeEmbedder(table)
        catalog.rebuild_semantic_index("nccl", embedder)

        lex, mode = catalog.search_evidence(
            "nccl", EXACT_ID_QUERY, top_k=3, mode="lexical", embedder=embedder
        )
        assert mode == "lexical"
        assert lex and lex[0]["original_run_id"] == "run-a"

        # Paraphrase has no shared rare tokens with the page → FTS weak/empty;
        # semantic recovers via fake alignment.
        sem, mode = catalog.search_evidence(
            "nccl", PARAPHRASE_QUERY, top_k=3, mode="semantic", embedder=embedder
        )
        assert mode == "semantic"
        assert sem and sem[0]["original_run_id"] == "run-a"

        hyb, mode = catalog.search_evidence(
            "nccl", EXACT_ID_QUERY, top_k=3, mode="hybrid", embedder=embedder
        )
        assert mode == "hybrid"
        assert hyb and any(h["original_run_id"] == "run-a" for h in hyb)


def test_semantic_and_hybrid_fallback_without_embedder(tmp_path: Path):
    with CampaignCatalog(tmp_path / "campaigns") as catalog:
        _attach_text_run(
            catalog,
            tmp_path,
            "run-a",
            WATCHDOG_TEXT,
            "https://github.com/ex/repo/issues/1",
        )
        hits, mode = catalog.search_evidence(
            "nccl", "NCCL watchdog", top_k=3, mode="semantic", embedder=None
        )
        assert mode == "lexical"
        assert hits and hits[0]["original_run_id"] == "run-a"
        hits2, mode2 = catalog.search_evidence(
            "nccl", "NCCL watchdog", top_k=3, mode="hybrid", embedder=None
        )
        assert mode2 == "lexical"
        assert hits2


def test_search_evidence_tool_citation_with_semantic_mode(tmp_path: Path):
    run_a = tmp_path / "run-a"
    _seed_run_a(run_a)
    campaigns = tmp_path / "campaigns"
    with CampaignCatalog(campaigns) as catalog:
        catalog.register_run(
            run_id="run-a", out_dir=run_a, outcome="max_turns_exhausted", source_count=1
        )
        catalog.attach_run("nccl", "run-a")
        passages = catalog.list_campaign_passages("nccl")
        table = {p["content"]: _unit(1.0, 0.0) for p in passages}
        table["NCCL watchdog timeout"] = _unit(1.0, 0.0)
        embedder = FakeEmbedder(table)
        catalog.rebuild_semantic_index("nccl", embedder)

    quote = "ProcessGroupNCCL watchdog fired after 600000 ms."

    def after_evidence(messages):
        tools = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        hit = next(t for t in tools if t.get("results") is not None)
        assert hit["ok"] and hit["results"]
        source_id = hit["results"][0]["source_id"]
        return "submit", {
            "answer": {"domain": "distributed_systems", "problem": "NCCL watchdog hang"},
            "evidence": [{"claim": "watchdog", "source_id": source_id, "quote": quote}],
        }

    result = research(
        "Find an NCCL watchdog failure",
        out_dir=tmp_path / "run-b",
        model="fake",
        client=ScriptedModel(
            [
                ("search_evidence", {"query": "NCCL watchdog timeout", "top_k": 5}),
                after_evidence,
            ]
        ),
        purpose="task_seed",
        campaign_id="nccl",
        campaigns_dir=campaigns,
        evidence_retrieval="semantic",
        embedder=embedder,
        auto_embedder=False,
        search=lambda q, s: [],
        fetch=lambda u, b: (_ for _ in ()).throw(AssertionError("no external fetch")),
    )
    assert result["evidence"][0]["source_id"].startswith("src_")
