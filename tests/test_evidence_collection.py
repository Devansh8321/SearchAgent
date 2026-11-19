"""V3-B: evidence_collection purpose — findings only, host envelope adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent import ResearchError, build_run_outcome, research
from search_agent.agent import EVIDENCE_SYSTEM, SEED_SYSTEM
from tests.test_agent import PAGE, URL, ScriptedModel, run, submit


def findings_submit(quote=None, findings=None):
    """Scripted submit({findings}) for evidence_collection."""

    def step(messages):
        if findings is not None:
            return "submit", {"findings": findings}
        fetched = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        source_id = next(f["source_id"] for f in fetched if "source_id" in f)
        return "submit", {
            "findings": [
                {
                    "claim": "The WAL header is 32 bytes.",
                    "source_id": source_id,
                    "quote": quote
                    or (
                        "The WAL header is 32 bytes in size and consists of eight "
                        "big-endian"
                    ),
                }
            ]
        }

    return step


def run_evidence(tmp_path: Path, steps, **kwargs):
    return research(
        "Establish the WAL header size from documentation.",
        out_dir=tmp_path,
        model="fake",
        client=ScriptedModel(steps),
        purpose="evidence_collection",
        search=lambda query, source: [{"title": "WAL", "url": URL, "snippet": "format"}],
        fetch=lambda url, blocked: (url, PAGE),
        **kwargs,
    )


def test_v2_task_seed_prompt_unchanged():
    assert "MISSION: You are the evidence-gathering research stage" in SEED_SYSTEM
    assert "evidence collector" in EVIDENCE_SYSTEM
    assert SEED_SYSTEM != EVIDENCE_SYSTEM


def test_evidence_collection_accepts_finding_with_quote(tmp_path: Path):
    result = run_evidence(tmp_path, [("web_fetch", {"url": URL}), findings_submit()])
    assert result["purpose"] == "evidence_collection"
    assert "answer" not in result
    assert "unresolved_questions" not in result
    assert len(result["findings"]) == 1
    assert result["findings"][0]["source_id"]
    meta = json.loads((tmp_path / "run.json").read_text())
    assert meta["outcome"] == "findings_accepted"
    messages = json.loads((tmp_path / "transcript.json").read_text())
    assert messages[0]["content"].startswith("ROLE\nYou are one bounded evidence collector")


def test_evidence_collection_rejects_bad_quote(tmp_path: Path):
    with pytest.raises(ResearchError):
        run_evidence(
            tmp_path,
            [
                ("web_fetch", {"url": URL}),
                findings_submit(quote="this quote is not on the page at all forever"),
            ],
            max_turns=2,
        )


def test_evidence_collection_allows_empty_findings(tmp_path: Path):
    result = run_evidence(
        tmp_path,
        [("web_fetch", {"url": URL}), findings_submit(findings=[])],
    )
    assert result["findings"] == []
    assert result["purpose"] == "evidence_collection"
    assert "unresolved_questions" not in result


def test_evidence_collection_rejects_seed_shaped_submit(tmp_path: Path):
    def bad_submit(messages):
        return "submit", {
            "answer": {"domain": "x", "problem": "y"},
            "evidence": [
                {
                    "claim": "c",
                    "source_id": "src",
                    "quote": "The WAL header is 32 bytes in size and consists of eight",
                }
            ],
        }

    with pytest.raises(ResearchError):
        run_evidence(
            tmp_path,
            [("web_fetch", {"url": URL}), bad_submit],
            max_turns=2,
        )


def test_build_run_outcome_completed_matches_slice_a(tmp_path: Path):
    result = run_evidence(tmp_path, [("web_fetch", {"url": URL}), findings_submit()])
    envelope = build_run_outcome(
        brief="Establish the WAL header size from documentation.",
        run_id=result["run_id"],
        out_dir=tmp_path,
        result=result,
        runs_used=1,
        runs_remaining=3,
    )
    assert envelope["status"] == "completed"
    assert envelope["runs_used"] == 1
    assert envelope["runs_remaining"] == 3
    assert len(envelope["findings"]) == 1
    assert "unresolved_questions" not in envelope
    assert envelope["sources_fetched"]


def test_build_run_outcome_failed_keeps_source_leads(tmp_path: Path):
    with pytest.raises(ResearchError):
        run_evidence(
            tmp_path,
            [("web_fetch", {"url": URL})],  # never submits
            max_turns=1,
        )
    meta = json.loads((tmp_path / "run.json").read_text())
    envelope = build_run_outcome(
        brief="Establish the WAL header size from documentation.",
        run_id=meta["run_id"],
        out_dir=tmp_path,
        error={"kind": "max_turns", "message": "no accepted submission"},
        runs_used=2,
        runs_remaining=2,
    )
    assert envelope["status"] == "failed"
    assert envelope["error"]["kind"] == "max_turns"
    assert "findings" not in envelope
    assert "unresolved_questions" not in envelope
    assert any(lead.get("url") == URL for lead in envelope["sources_fetched"])


def test_task_seed_regression_still_works(tmp_path: Path):
    # Existing helper path without purpose stays string schema.
    result = run(tmp_path, [("web_fetch", {"url": URL}), submit()])
    assert "purpose" not in result
    assert "answer" in result
