"""V4 smoke follow-ups: researcher finalize window, truncation feedback, supervisor finish phase."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from search_agent.agent import (
    FINALIZE_NOTICE,
    FINALIZE_TOOL_REJECT,
    TRUNCATED_SUBMIT_RECOVERY,
    ResearchError,
    _finalize_turn_count,
    _malformed_tool_args_reply,
    research,
)
from search_agent.supervisor import run_supervisor
from tests.test_agent import PAGE, URL, ScriptedModel
from tests.test_evidence_collection import findings_submit
from tests.test_supervisor import _completion

# --- researcher: finalize window -------------------------------------------------


class RecordingModel(ScriptedModel):
    def __init__(self, steps):
        super().__init__(steps)
        self.calls: list[dict] = []

    def create(self, *, messages, tools=None, **kwargs):
        self.calls.append(
            {
                "tools": [t["function"]["name"] for t in tools or []],
                "messages": list(messages),
            }
        )
        return super().create(messages=messages, **kwargs)


def _run_recorded(tmp_path: Path, steps, max_turns: int):
    model = RecordingModel(steps)
    result = research(
        "Establish the WAL header size from documentation.",
        out_dir=tmp_path,
        model="fake",
        client=model,
        purpose="evidence_collection",
        max_turns=max_turns,
        search=lambda query, source: [{"title": "WAL", "url": URL, "snippet": "format"}],
        fetch=lambda url, blocked: (url, PAGE),
        auto_embedder=False,
    )
    return result, model


def test_finalize_turn_count_scales_with_budget():
    assert _finalize_turn_count(30) == 5
    assert _finalize_turn_count(6) == 2
    assert _finalize_turn_count(1) == 0
    assert _finalize_turn_count(2) == 1


def test_finalize_window_exposes_submit_only_on_last_turns(tmp_path: Path):
    # max_turns=6 -> finalize from turn 5 (2 finalize turns). Turns 1-4 keep discovery tools.
    steps = [
        ("web_fetch", {"url": URL}),
        ("search", {"query": "wal", "source": "web"}),
        ("search", {"query": "wal header", "source": "web"}),
        ("search", {"query": "wal format", "source": "web"}),
        ("web_fetch", {"url": URL}),  # turn 5: non-submit, must be rejected by the host
        findings_submit(),  # turn 6: submit still accepted
    ]
    result, model = _run_recorded(tmp_path, steps, max_turns=6)

    assert len(model.calls) == 6
    for call in model.calls[:4]:
        assert "web_fetch" in call["tools"] and "search" in call["tools"]
    for call in model.calls[4:]:
        assert call["tools"] == ["submit"]

    # The notice is appended to the conversation once, at the first finalize turn.
    first_seen = [
        i
        for i, call in enumerate(model.calls)
        if any(FINALIZE_NOTICE in str(m.get("content")) for m in call["messages"])
    ]
    assert first_seen[0] == 4
    final_messages = model.calls[-1]["messages"]
    assert sum(FINALIZE_NOTICE in str(m.get("content")) for m in final_messages) == 1

    transcript = json.loads((tmp_path / "transcript.json").read_text())
    tool_msgs = [m for m in transcript if m["role"] == "tool"]
    rejected = [json.loads(m["content"]) for m in tool_msgs if FINALIZE_TOOL_REJECT in m["content"]]
    assert len(rejected) == 1 and rejected[0]["ok"] is False
    # The rejected call still has a paired tool message (tool_call_id preserved).
    assert all(m.get("tool_call_id") for m in tool_msgs)
    assert result["purpose"] == "evidence_collection"
    assert len(result["findings"]) == 1


def test_early_accepted_submit_ends_loop(tmp_path: Path):
    steps = [("web_fetch", {"url": URL}), findings_submit()]
    _, model = _run_recorded(tmp_path, steps, max_turns=30)
    assert len(model.calls) == 2


# --- researcher: truncated submit feedback ---------------------------------------


def _raw_completion(name: str, raw_args: str, finish_reason: str):
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "created": 0,
            "model": "fake",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"raw-{name}",
                                "type": "function",
                                "function": {"name": name, "arguments": raw_args},
                            }
                        ],
                    },
                }
            ],
        }
    )


class TruncatingModel:
    """Turn 2 returns a submit cut off by the output limit; later turns replay steps."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, messages, **_):
        step = self.steps.pop(0)
        if step == "truncated":
            return _raw_completion("submit", '{"findings": ', "length")
        name, args = step(messages) if callable(step) else step
        return _completion(name, args)


def test_truncated_submit_is_reported_not_parsed(tmp_path: Path):
    model = TruncatingModel(
        [
            ("web_fetch", {"url": URL}),
            "truncated",
            findings_submit(),
        ]
    )
    research(
        "Establish the WAL header size from documentation.",
        out_dir=tmp_path,
        model="fake",
        client=model,
        purpose="evidence_collection",
        search=lambda query, source: [{"title": "WAL", "url": URL, "snippet": "format"}],
        fetch=lambda url, blocked: (url, PAGE),
        auto_embedder=False,
    )
    transcript = json.loads((tmp_path / "transcript.json").read_text())
    tool_msgs = [json.loads(m["content"]) for m in transcript if m["role"] == "tool"]
    truncated = [m for m in tool_msgs if "truncated" in str(m.get("error", ""))]
    assert len(truncated) == 1
    assert truncated[0]["ok"] is False
    assert truncated[0]["recovery"] == TRUNCATED_SUBMIT_RECOVERY


def test_length_reply_only_applies_to_submit():
    reply = _malformed_tool_args_reply(
        tool_name="submit", purpose="evidence_collection", finish_reason="length"
    )
    assert reply["ok"] is False
    assert "example" in reply
    assert reply["recovery"] == TRUNCATED_SUBMIT_RECOVERY

    other = _malformed_tool_args_reply(tool_name="bash", finish_reason="length")
    assert other["recovery"] != TRUNCATED_SUBMIT_RECOVERY
    assert "output limit" not in other["error"]


def test_malformed_submit_without_length_keeps_structural_feedback():
    reply = _malformed_tool_args_reply(
        tool_name="submit", purpose="evidence_collection", finish_reason="tool_calls"
    )
    assert "complete JSON object" in reply["error"]
    assert reply["recovery"] != TRUNCATED_SUBMIT_RECOVERY


# --- supervisor: finish-only phase after budget exhaustion ------------------------


class RecordingSupervisor:
    def __init__(self, steps):
        self.steps = list(steps)
        self.tool_sets: list[list[str]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, messages, tools=None, **_):
        self.tool_sets.append([t["function"]["name"] for t in tools or []])
        name, args = self.steps.pop(0)
        return _completion(name, args)


def _envelope(brief: str) -> dict:
    return {
        "run_id": "run-1",
        "status": "completed",
        "brief": brief,
        "findings": [],
        "investigation_summary": {"examined": [], "established": "", "limitations": "none"},
        "sources_fetched": [],
        "usage": {},
    }


def _valid_legacy_finish() -> dict:
    return {
        "seed": {"domain": "ml_training", "problem": "VPP divergence"},
        "evidence": [],
        "status": "incomplete_budget",
        "confidence": "low",
        "open_gaps": ["no primary source yet"],
        "rationale": "budget exhausted after one handoff",
    }


def test_supervisor_removes_only_conduct_research_after_run_budget(tmp_path: Path):
    client = RecordingSupervisor(
        [
            ("conduct_research", {"brief": "discover"}),
            # Run budget is spent: conduct_research is removed, search stays usable.
            ("conduct_research", {"brief": "too many"}),
            ("search_campaign_evidence", {"query": "anything"}),
            # Schema-invalid finish: rejected with a correction instruction.
            ("finish_campaign", {}),
            ("finish_campaign", _valid_legacy_finish()),
        ]
    )
    out = run_supervisor(
        "obj",
        campaign_id="post-run-budget",
        model="fake",
        client=client,
        conduct_research=lambda brief: _envelope(brief),
        search_evidence_fn=lambda q, k: [{"quote": "hit", "query": q}],
        max_research_runs=1,
        max_supervisor_turns=6,
        checkpoint_path=tmp_path / "prb.checkpoint.json",
    )

    assert client.tool_sets[0] == [
        "conduct_research",
        "search_campaign_evidence",
        "finish_campaign",
    ]
    assert client.tool_sets[1:] == [["search_campaign_evidence", "finish_campaign"]] * 4

    tool_msgs = [json.loads(m["content"]) for m in out["transcript"] if m["role"] == "tool"]
    blocked = [
        m
        for m in tool_msgs
        if "available tools: search_campaign_evidence" in str(m.get("error", ""))
    ]
    assert len(blocked) == 1 and blocked[0]["ok"] is False
    search_hits = [m for m in tool_msgs if m.get("ok") is True and "results" in m]
    assert len(search_hits) == 1 and search_hits[0]["results"][0]["quote"] == "hit"
    rejected = [m for m in tool_msgs if m.get("ok") is False and "correction" in m]
    assert rejected, "schema-invalid finish should carry a correction instruction"
    assert out["result"]["status"] == "incomplete_budget"


def test_supervisor_forced_finalization_after_turn_budget(tmp_path: Path):
    """After max_supervisor_turns, only finish_campaign is exposed for 1 + 2 turns."""
    client = RecordingSupervisor(
        [
            ("conduct_research", {"brief": "discover"}),  # turn 1 (normal)
            ("search_campaign_evidence", {"query": "q"}),  # turn 2 (normal; exhausts budget)
            ("finish_campaign", {}),  # turn 3 (forced initial)
            ("finish_campaign", {}),  # turn 4 (forced correction 1)
            ("finish_campaign", _valid_legacy_finish()),  # turn 5 (forced correction 2)
        ]
    )
    out = run_supervisor(
        "obj",
        campaign_id="forced-finalize",
        model="fake",
        client=client,
        conduct_research=lambda brief: _envelope(brief),
        max_research_runs=1,
        max_supervisor_turns=2,
        checkpoint_path=tmp_path / "ff.checkpoint.json",
    )

    assert client.tool_sets[0] == [
        "conduct_research",
        "search_campaign_evidence",
        "finish_campaign",
    ]
    assert client.tool_sets[1] == ["search_campaign_evidence", "finish_campaign"]
    assert client.tool_sets[2:] == [["finish_campaign"]] * 3
    assert out["usage"]["turns"] == 5
    assert out["result"]["status"] == "incomplete_budget"


def test_supervisor_forced_finalization_rejects_other_tools_and_caps_at_three_turns(
    tmp_path: Path,
):
    client = RecordingSupervisor(
        [
            ("conduct_research", {"brief": "discover"}),  # turn 1 (normal)
            ("search_campaign_evidence", {"query": "blocked"}),  # turn 2 (forced 1)
            ("finish_campaign", {}),  # turn 3 (forced 2)
            ("finish_campaign", {}),  # turn 4 (forced 3 -> exhausted)
        ]
    )
    with pytest.raises(ResearchError, match="last validation errors"):
        run_supervisor(
            "obj",
            campaign_id="forced-exhaust",
            model="fake",
            client=client,
            conduct_research=lambda brief: _envelope(brief),
            max_research_runs=1,
            max_supervisor_turns=1,
            checkpoint_path=tmp_path / "fe.checkpoint.json",
        )
    assert client.tool_sets[1:] == [["finish_campaign"]] * 3
    assert (tmp_path / "fe.checkpoint.json").is_file()


def test_malformed_finish_campaign_reminder_uses_v4_fields():
    from search_agent.supervisor import _malformed_supervisor_tool_args

    reply = _malformed_supervisor_tool_args("finish_campaign", mode="planner")
    assert reply["ok"] is False
    assert "requirement_coverage" in reply["error"]
    assert "construction_direction" in reply["error"]
    assert "candidate_direction" not in reply["error"]
    assert "supporting_refs" not in reply["error"]


def test_finalize_allows_registering_an_inspected_sandbox_file(tmp_path: Path):
    """bash output is not citable; read_sandbox_file must stay usable in finalization."""
    from tests.test_sandbox import FakeSandbox

    sandbox = FakeSandbox(tmp_path / "workspace")
    steps = [
        ("bash", {"command": "git clone https://github.com/acme/codec repo"}),
        ("search", {"query": "a", "source": "web"}),
        ("search", {"query": "b", "source": "web"}),
        ("search", {"query": "c", "source": "web"}),
        ("search", {"query": "d", "source": "web"}),
        ("search", {"query": "e", "source": "web"}),
        ("search", {"query": "f", "source": "web"}),
        ("read_sandbox_file", {"path": "/work/repo/decode.c"}),  # turn 8: finalize
        findings_submit(quote="return n - 1;  /* drops the last frame */"),  # turn 9
    ]
    model = RecordingModel(steps)
    result = research(
        "Find the off-by-one in the frame helper.",
        out_dir=tmp_path,
        model="fake",
        client=model,
        purpose="evidence_collection",
        max_turns=9,
        sandbox=sandbox,
        search=lambda query, source: [{"title": "x", "url": URL, "snippet": "y"}],
        fetch=lambda url, blocked: (url, PAGE),
        auto_embedder=False,
    )
    assert len(model.calls) == 9
    assert set(model.calls[7]["tools"]) == {"read_sandbox_file", "submit"}
    assert set(model.calls[8]["tools"]) == {"read_sandbox_file", "submit"}
    transcript = json.loads((tmp_path / "transcript.json").read_text())
    tool_msgs = [m["content"] for m in transcript if m["role"] == "tool"]
    assert not any(FINALIZE_TOOL_REJECT in m for m in tool_msgs)
    assert result["purpose"] == "evidence_collection"
    assert len(result["findings"]) == 1
