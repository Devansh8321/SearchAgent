"""C1: run identity and safe out_dir lifecycle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent import ResearchError, research
from search_agent.run_meta import assert_fresh_out_dir, load_run_manifest
from tests.test_agent import ScriptedModel, run, submit


def test_assert_fresh_rejects_failed_run_with_sources(tmp_path: Path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "index.jsonl").write_text("{}\n")
    with pytest.raises(FileExistsError, match="sources"):
        assert_fresh_out_dir(tmp_path)


def test_assert_fresh_rejects_transcript(tmp_path: Path):
    (tmp_path / "transcript.json").write_text("[]")
    with pytest.raises(FileExistsError, match="transcript"):
        assert_fresh_out_dir(tmp_path)


def test_assert_fresh_rejects_provider_logs(tmp_path: Path):
    provider = tmp_path / "provider"
    provider.mkdir()
    (provider / "research01_0001.json").write_text("{}")
    with pytest.raises(FileExistsError, match="provider"):
        assert_fresh_out_dir(tmp_path)


def test_successful_run_writes_run_manifest(tmp_path: Path):
    result = run(tmp_path, [("web_fetch", {"url": "https://example.org/walformat"}), submit()])
    meta = load_run_manifest(tmp_path)
    assert meta is not None
    assert meta["outcome"] == "seed_accepted"
    assert meta["run_id"].startswith("run-")
    assert meta["source_count"] >= 1
    assert result["run_id"] == meta["run_id"]
    assert (tmp_path / "result.json").is_file()


def test_exhausted_run_writes_manifest_without_result(tmp_path: Path):
    with pytest.raises(ResearchError):
        research(
            "x",
            out_dir=tmp_path,
            model="fake",
            client=ScriptedModel([("search", {"query": "x", "source": "web"})] * 3),
            max_turns=2,
            search=lambda q, s: [{"title": "t", "url": "https://example.org/a", "snippet": ""}],
            fetch=lambda u, b: (u, "hello world pages"),
            auto_embedder=False,
        )
    assert not (tmp_path / "result.json").exists()
    meta = load_run_manifest(tmp_path)
    assert meta is not None
    assert meta["outcome"] == "max_turns_exhausted"
    assert meta["source_count"] >= 0
    with pytest.raises(FileExistsError):
        research(
            "again",
            out_dir=tmp_path,
            model="fake",
            client=ScriptedModel([]),
            auto_embedder=False,
        )


def test_distinct_runs_get_distinct_ids(tmp_path: Path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    ra = run(a, [("web_fetch", {"url": "https://example.org/walformat"}), submit()])
    rb = run(b, [("web_fetch", {"url": "https://example.org/walformat"}), submit()])
    assert ra["run_id"] != rb["run_id"]
