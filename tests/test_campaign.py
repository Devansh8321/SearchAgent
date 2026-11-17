"""C2/C3: campaign catalog, import, refresh, search_evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent import CampaignCatalog, research
from search_agent.agent import check_evidence
from search_agent.run_meta import load_run_manifest
from search_agent.sources import SourceError, SourceStore
from tests.test_agent import PAGE, URL, ScriptedModel, run, submit


NCCL_PAGE = (
    "NCCL collective watchdog timeout\n"
    "Training hangs when a rank exits during allreduce.\n"
    "ProcessGroupNCCL watchdog fired after 600000 ms.\n"
)


def _seed_run_a(out: Path, text: str = NCCL_PAGE, url: str = "https://github.com/ex/repo/issues/1"):
    store = SourceStore(out / "sources")
    record = store.add(text, kind="web_fetch", requested_url=url, final_url=url)
    (out / "run.json").write_text(
        json.dumps(
            {
                "run_id": "run-a",
                "outcome": "max_turns_exhausted",
                "started_at": "2026-11-15T12:00:00+00:00",
                "ended_at": "2026-11-15T12:10:00+00:00",
                "source_count": 1,
            }
        )
    )
    (out / "transcript.json").write_text("[]")
    return record


def test_import_snapshot_preserves_capture_and_new_id(tmp_path: Path):
    run_a = tmp_path / "run-a"
    record = _seed_run_a(run_a)
    campaigns = tmp_path / "campaigns"
    with CampaignCatalog(campaigns) as catalog:
        catalog.register_run(
            run_id="run-a",
            out_dir=run_a,
            outcome="max_turns_exhausted",
            started_at="2026-11-15T12:00:00+00:00",
            ended_at="2026-11-15T12:10:00+00:00",
            source_count=1,
        )
        catalog.attach_run("nccl", "run-a")
        active = SourceStore(tmp_path / "run-b" / "sources")
        # Pre-seed active store so the imported id is a new local sequence number.
        active.add(
            "unrelated prior page\n",
            kind="web_fetch",
            requested_url="https://example.org/other",
            final_url="https://example.org/other",
        )
        imported = catalog.import_snapshot("nccl", "run-a", record["source_id"], active)
        assert imported["source_id"] == "src_000002"
        assert imported["fetched_at"] == record["fetched_at"]
        assert imported["imported_from"] == {
            "run_id": "run-a",
            "source_id": record["source_id"],
        }
        again = catalog.import_snapshot("nccl", "run-a", record["source_id"], active)
        assert again["source_id"] == imported["source_id"]
        by_id = {imported["source_id"]: imported}
        quote = "ProcessGroupNCCL watchdog fired after 600000 ms."
        verified, errors, _ = check_evidence(
            [{"claim": "watchdog", "source_id": imported["source_id"], "quote": quote}],
            by_id,
            active.root,
        )
        assert errors == []
        assert verified


def test_other_campaign_cannot_get_snapshot(tmp_path: Path):
    run_a = tmp_path / "run-a"
    record = _seed_run_a(run_a)
    with CampaignCatalog(tmp_path / "campaigns") as catalog:
        catalog.register_run(run_id="run-a", out_dir=run_a, outcome="max_turns_exhausted")
        catalog.attach_run("nccl", "run-a")
        catalog.create_campaign("other")
        with pytest.raises(SourceError, match="not attached"):
            catalog.get_snapshot("other", "run-a", record["source_id"])


def test_corrupt_hash_rejected_on_import(tmp_path: Path):
    run_a = tmp_path / "run-a"
    record = _seed_run_a(run_a)
    with CampaignCatalog(tmp_path / "campaigns") as catalog:
        catalog.register_run(run_id="run-a", out_dir=run_a, outcome="max_turns_exhausted")
        catalog.attach_run("nccl", "run-a")
        text_path = run_a / "sources" / f"{record['sha256']}.txt"
        text_path.write_text("tampered content that breaks the hash\n")
        with pytest.raises(SourceError, match="content_sha256"):
            catalog.get_snapshot("nccl", "run-a", record["source_id"])


def test_workspace_sources_not_indexed(tmp_path: Path):
    run_a = tmp_path / "run-a"
    store = SourceStore(run_a / "sources")
    store.add("model authored note\n", kind="read_file", origin="workspace:notes.txt")
    (run_a / "run.json").write_text(
        json.dumps({"run_id": "run-a", "outcome": "max_turns_exhausted", "source_count": 1})
    )
    (run_a / "transcript.json").write_text("[]")
    with CampaignCatalog(tmp_path / "campaigns") as catalog:
        catalog.register_run(run_id="run-a", out_dir=run_a, outcome="max_turns_exhausted")
        catalog.attach_run("nccl", "run-a")
        hits = catalog.search_passages("nccl", "authored note")
        assert hits == []


def test_web_fetch_refresh_unchanged_records_check(tmp_path: Path):
    pages = {URL: PAGE}

    def fetch(url, blocked):
        return url, pages[url]

    research(
        "How large is the WAL header?",
        out_dir=tmp_path,
        model="fake",
        client=ScriptedModel(
            [
                ("web_fetch", {"url": URL}),
                ("web_fetch", {"url": URL, "refresh": True}),
                submit(),
            ]
        ),
        search=lambda q, s: [{"title": "WAL", "url": URL, "snippet": ""}],
        fetch=fetch,
        auto_embedder=False,
    )
    checks = (tmp_path / "sources" / "checks.jsonl").read_text().strip().splitlines()
    assert len(checks) == 1
    event = json.loads(checks[0])
    assert event["event"] == "checked"
    index_lines = (tmp_path / "sources" / "index.jsonl").read_text().strip().splitlines()
    assert len(index_lines) == 1  # no second occurrence for identical bytes


def test_web_fetch_refresh_changed_creates_new_snapshot(tmp_path: Path):
    state = {"n": 0}

    def fetch(url, blocked):
        state["n"] += 1
        if state["n"] == 1:
            return url, PAGE
        return url, PAGE + "\nExtra trailing note for refresh.\n"

    def submit_second(messages):
        fetched = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        # use the latest source_id
        source_id = [f["source_id"] for f in fetched if "source_id" in f][-1]
        return "submit", {
            "answer": "32 bytes",
            "evidence": [
                {
                    "claim": "header",
                    "source_id": source_id,
                    "quote": "The WAL header is 32 bytes in size and consists of eight big-endian",
                }
            ],
        }

    research(
        "How large is the WAL header?",
        out_dir=tmp_path,
        model="fake",
        client=ScriptedModel(
            [
                ("web_fetch", {"url": URL}),
                ("web_fetch", {"url": URL, "refresh": True}),
                submit_second,
            ]
        ),
        search=lambda q, s: [{"title": "WAL", "url": URL, "snippet": ""}],
        fetch=fetch,
        auto_embedder=False,
    )
    index_lines = (tmp_path / "sources" / "index.jsonl").read_text().strip().splitlines()
    assert len(index_lines) == 2


def test_search_evidence_cross_run_and_scope(tmp_path: Path):
    run_a = tmp_path / "run-a"
    record = _seed_run_a(run_a)
    campaigns = tmp_path / "campaigns"
    with CampaignCatalog(campaigns) as catalog:
        catalog.register_run(
            run_id="run-a",
            out_dir=run_a,
            outcome="max_turns_exhausted",
            source_count=1,
        )
        catalog.attach_run("nccl", "run-a")

    quote = "ProcessGroupNCCL watchdog fired after 600000 ms."

    def after_evidence(messages):
        tools = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        hit = next(t for t in tools if t.get("results") is not None)
        assert hit["ok"] and hit["results"]
        source_id = hit["results"][0]["source_id"]
        assert hit["results"][0]["captured_at"]
        assert hit["results"][0]["original_run_id"] == "run-a"
        return "submit", {
            "answer": {"domain": "distributed_systems", "problem": "NCCL watchdog hang"},
            "evidence": [{"claim": "watchdog", "source_id": source_id, "quote": quote}],
        }

    run_b = tmp_path / "run-b"
    result = research(
        "Find an NCCL watchdog failure",
        out_dir=run_b,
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
        auto_embedder=False,
        search=lambda q, s: [],
        fetch=lambda u, b: (_ for _ in ()).throw(AssertionError("no external fetch")),
    )
    assert result["campaign_id"] == "nccl"
    assert result["evidence"][0]["source_id"].startswith("src_")

    run_c = tmp_path / "run-c"

    def expect_empty(messages):
        tools = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        hit = tools[0]
        assert hit["ok"]
        assert hit.get("results") == []
        return "submit", {
            "answer": {"domain": "x", "problem": "y " + "z" * 20},
            "evidence": [
                {
                    "claim": "x",
                    "source_id": "src_000001",
                    "quote": "not present in any source at all here",
                }
            ],
        }

    # Other campaign: no passages; submit will fail quote — exhaust turns
    with pytest.raises(Exception):
        research(
            "unrelated",
            out_dir=run_c,
            model="fake",
            client=ScriptedModel(
                [
                    ("search_evidence", {"query": "NCCL watchdog timeout"}),
                    expect_empty,
                ]
            ),
            purpose="task_seed",
            campaign_id="other",
            campaigns_dir=campaigns,
            max_turns=2,
            auto_embedder=False,
            search=lambda q, s: [],
            fetch=lambda u, b: (u, "unrelated page without the quote text needed"),
        )
    # ensure run-a snapshot untouched
    original = (run_a / "sources" / f"{record['sha256']}.txt").read_text()
    assert "ProcessGroupNCCL" in original
