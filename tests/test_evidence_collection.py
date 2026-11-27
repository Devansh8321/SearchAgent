"""V3-B: evidence_collection purpose — findings only, host envelope adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent import ResearchError, build_run_outcome, research
from search_agent.agent import (
    EVIDENCE_SYSTEM,
    SANDBOX_SYSTEM,
    _malformed_tool_args_reply,
    _tools,
)
from tests.brief_fixtures import load_brief
from tests.test_agent import PAGE, URL, ScriptedModel, run, submit


def default_summary(**overrides):
    summary = {
        "examined": ["WAL documentation page"],
        "established": "The WAL header size is documented as 32 bytes.",
        "limitations": "",
    }
    summary.update(overrides)
    return summary


def findings_submit(quote=None, findings=None, investigation_summary=None):
    """Scripted submit({findings, investigation_summary}) for evidence_collection."""

    def step(messages):
        summary = (
            investigation_summary
            if investigation_summary is not None
            else default_summary()
        )
        if findings is not None:
            return "submit", {
                "findings": findings,
                "local_probes": [],
                "investigation_summary": summary,
            }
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
            ],
            "local_probes": [],
            "investigation_summary": summary,
        }

    return step


def run_evidence(tmp_path: Path, steps, **kwargs):
    return research(
        "Establish the WAL header size from documentation.",
        out_dir=tmp_path,
        model="fake",
        client=ScriptedModel(steps),
        purpose="evidence_collection",
        planner_brief=load_brief(),
        search=lambda query, source: [{"title": "WAL", "url": URL, "snippet": "format"}],
        fetch=lambda url, blocked: (url, PAGE),
        **kwargs,
    )


def test_evidence_system_is_the_only_collection_prompt():
    from search_agent import agent as agent_module

    assert "technical research subagent" in EVIDENCE_SYSTEM
    assert not hasattr(agent_module, "SEED_SYSTEM")


def test_evidence_system_requires_contiguous_verbatim_quotes():
    assert "RETURN" in EVIDENCE_SYSTEM
    assert "investigation_summary" in EVIDENCE_SYSTEM
    assert "CONTINUITY" in EVIDENCE_SYSTEM
    assert "search_evidence" in EVIDENCE_SYSTEM
    assert "16–1000 characters" in EVIDENCE_SYSTEM
    assert "Do not concatenate distant passages" in EVIDENCE_SYSTEM
    assert "Do not resubmit the same rejected" in EVIDENCE_SYSTEM
    assert "unchanged" in EVIDENCE_SYSTEM
    assert "read_sandbox_file" in EVIDENCE_SYSTEM


def test_sandbox_system_teaches_proactive_repo_investigation():
    assert "SANDBOX INVESTIGATION" in SANDBOX_SYSTEM
    assert "actively consider obtaining the repository" in SANDBOX_SYSTEM
    assert "read_sandbox_file" in SANDBOX_SYSTEM
    assert "Source IDs are not filesystem paths" in SANDBOX_SYSTEM
    assert "do not clone repositories without a research purpose" in SANDBOX_SYSTEM
    assert "Example investigation" in SANDBOX_SYSTEM
    assert "Inspect source\ncode when it would clarify" in EVIDENCE_SYSTEM or (
        "Inspect source code when it would clarify" in EVIDENCE_SYSTEM
    )


def test_sandbox_tool_descriptions_ground_paths_and_citations():
    tools = {t["function"]["name"]: t["function"] for t in _tools({"type": "string"}, True)}
    assert "bash" in tools and "read_sandbox_file" in tools
    assert "read_file" not in tools
    bash = tools["bash"]["description"]
    assert "execution_id" in bash and "output_quote" in bash
    assert "read_sandbox_file" in bash
    reader = tools["read_sandbox_file"]["description"]
    assert "does not read web pages, URLs, or registered" in reader
    path = tools["read_sandbox_file"]["parameters"]["properties"]["path"]["description"]
    assert "Not a URL, source_id" in path
    web = tools["web_fetch"]["description"]
    assert "does NOT create a file in /work" in web


def test_sandbox_system_appended_only_when_sandbox_enabled(tmp_path: Path):
    run_evidence(
        tmp_path / "no_sb",
        [("web_fetch", {"url": URL}), findings_submit()],
        auto_embedder=False,
    )
    no_sb = json.loads((tmp_path / "no_sb" / "transcript.json").read_text())[0]["content"]
    assert "SANDBOX INVESTIGATION" not in no_sb

    from tests.test_sandbox import FakeSandbox

    run_evidence(
        tmp_path / "with_sb",
        [("web_fetch", {"url": URL}), findings_submit()],
        sandbox=FakeSandbox(tmp_path / "with_sb" / "workspace"),
        auto_embedder=False,
    )
    with_sb = json.loads((tmp_path / "with_sb" / "transcript.json").read_text())[0]["content"]
    assert "SANDBOX INVESTIGATION" in with_sb
    assert "read_sandbox_file" in with_sb


def tool_outputs_from(tmp_path: Path):
    messages = json.loads((tmp_path / "transcript.json").read_text())
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


def test_web_fetch_labels_source_type(tmp_path: Path):
    run_evidence(
        tmp_path,
        [("web_fetch", {"url": URL}), findings_submit()],
        auto_embedder=False,
    )
    opened = next(o for o in tool_outputs_from(tmp_path) if o.get("source_id"))
    assert opened["source_type"] == "web"


def test_submit_reports_valid_indices_for_mixed_findings(tmp_path: Path):
    def mixed_submit(messages):
        fetched = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        source_id = next(f["source_id"] for f in fetched if "source_id" in f)
        return "submit", {
            "findings": [
                {
                    "claim": "header is 32 bytes",
                    "source_id": source_id,
                    "quote": (
                        "The WAL header is 32 bytes in size and consists of eight "
                        "big-endian"
                    ),
                },
                {
                    "claim": "invented",
                    "source_id": source_id,
                    "quote": "this quote is definitely not on the page at all forever",
                },
            ],
            "local_probes": [],
            "investigation_summary": default_summary(),
        }

    def keep_good(messages):
        fetched = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        source_id = next(f["source_id"] for f in fetched if "source_id" in f)
        return "submit", {
            "findings": [
                {
                    "claim": "header is 32 bytes",
                    "source_id": source_id,
                    "quote": (
                        "The WAL header is 32 bytes in size and consists of eight "
                        "big-endian"
                    ),
                }
            ],
            "local_probes": [],
            "investigation_summary": default_summary(),
        }

    result = run_evidence(
        tmp_path,
        [("web_fetch", {"url": URL}), mixed_submit, keep_good],
        auto_embedder=False,
    )
    refused = next(o for o in tool_outputs_from(tmp_path) if o.get("ok") is False)
    assert refused["valid_indices"] == [0]
    assert refused["errors"][0]["index"] == 1
    assert refused["errors"][0]["code"] == "quote_not_verbatim"
    assert "Retain valid findings and local_probes" in refused["recovery"]
    assert len(result["findings"]) == 1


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
    assert messages[0]["content"].startswith("ROLE\nYou are a technical research subagent")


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
        [
            ("web_fetch", {"url": URL}),
            findings_submit(
                findings=[],
                investigation_summary=default_summary(
                    established="",
                    limitations="No defensible claim established from the page.",
                ),
            ),
        ],
    )
    assert result["findings"] == []
    assert result["purpose"] == "evidence_collection"
    assert result["investigation_summary"]["limitations"]
    assert "unresolved_questions" not in result


def test_evidence_collection_accepts_summary_over_advisory_limits(tmp_path: Path):
    over_limit = "x" * 1220
    result = run_evidence(
        tmp_path,
        [
            ("web_fetch", {"url": URL}),
            findings_submit(
                findings=[],
                investigation_summary=default_summary(
                    examined=["y" * 210] * 9,
                    established=over_limit,
                    limitations="",
                ),
            ),
        ],
    )
    assert result["investigation_summary"]["established"] == over_limit
    assert len(result["investigation_summary"]["examined"]) == 9


def test_summary_limits_advertised_but_not_enforced():
    from search_agent.agent import _enforced_findings_schema, load_findings_schema

    advertised = load_findings_schema()["properties"]["investigation_summary"]
    enforced = _enforced_findings_schema(load_findings_schema())["properties"][
        "investigation_summary"
    ]
    assert advertised["properties"]["established"]["maxLength"] == 800
    assert advertised["properties"]["examined"]["maxItems"] == 8
    assert "maxLength" not in enforced["properties"]["established"]
    assert "maxItems" not in enforced["properties"]["examined"]
    assert "maxLength" not in enforced["properties"]["examined"]["items"]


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


def test_malformed_submit_args_include_findings_example():
    reply = _malformed_tool_args_reply(
        tool_name="submit", purpose="evidence_collection"
    )
    assert reply["ok"] is False
    assert "complete JSON object" in reply["error"]
    assert reply["example"]["investigation_summary"]["examined"]
    assert reply["example"]["findings"][0]["source_id"].startswith("src_")
    assert reply["example"]["findings"][0]["claim"].startswith("<")
    assert "investigation_summary" in reply["recovery"]
    assert "valid_indices" in reply["recovery"]


def test_malformed_non_submit_args_stay_generic():
    reply = _malformed_tool_args_reply(tool_name="bash", purpose="evidence_collection")
    assert reply["ok"] is False
    assert "example" not in reply
    assert "bash" in reply["recovery"]


def test_evidence_collection_requires_investigation_summary(tmp_path: Path):
    def missing_summary(messages):
        fetched = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        source_id = next(f["source_id"] for f in fetched if "source_id" in f)
        return "submit", {
            "findings": [
                {
                    "claim": "The WAL header is 32 bytes.",
                    "source_id": source_id,
                    "quote": (
                        "The WAL header is 32 bytes in size and consists of eight "
                        "big-endian"
                    ),
                }
            ]
        }

    with pytest.raises(ResearchError):
        run_evidence(
            tmp_path,
            [("web_fetch", {"url": URL}), missing_summary],
            max_turns=2,
            auto_embedder=False,
        )


def test_evidence_collection_persists_investigation_summary(tmp_path: Path):
    result = run_evidence(tmp_path, [("web_fetch", {"url": URL}), findings_submit()])
    assert result["investigation_summary"]["examined"]
    assert "32 bytes" in result["investigation_summary"]["established"]
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["investigation_summary"]["established"]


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
    assert envelope["investigation_summary"]["established"]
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
