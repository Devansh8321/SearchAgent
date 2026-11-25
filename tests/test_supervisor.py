"""V3-A: supervisor foundation — three tools, automatic conduct_research handoff."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from search_agent.agent import ResearchError
from search_agent.supervisor import SUPERVISOR_SYSTEM, run_supervisor, supervisor_tools


def test_supervisor_system_requires_grounded_synthesis():
    assert "GROUNDED SYNTHESIS" in SUPERVISOR_SYSTEM
    assert "Evidence about one product does not establish the same behavior" in SUPERVISOR_SYSTEM
    assert "DELEGATION AND REVIEW" in SUPERVISOR_SYSTEM
    assert "Seek repository\ninspection or bounded probes" in SUPERVISOR_SYSTEM or (
        "Seek repository inspection or bounded probes" in SUPERVISOR_SYSTEM
    )
    assert "COMPLETION" in SUPERVISOR_SYSTEM
    assert "Author Agent" in SUPERVISOR_SYSTEM


def _completion(name: str, args: dict):
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "created": 0,
            "model": "fake",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call-{name}",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args),
                                },
                            }
                        ],
                    },
                }
            ],
        }
    )


class ScriptedSupervisor:
    def __init__(self, steps):
        self.steps = list(steps)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.briefs: list[str] = []

    def create(self, *, messages, **_):
        step = self.steps.pop(0)
        name, args = step(messages) if callable(step) else step
        if name == "conduct_research":
            self.briefs.append(str(args.get("brief") or ""))
        return _completion(name, args)


def test_v3a_tool_surface_is_three_tools():
    names = [t["function"]["name"] for t in supervisor_tools()]
    assert names == [
        "conduct_research",
        "search_campaign_evidence",
        "finish_campaign",
    ]


def test_v3a_supervisor_narrows_brief_then_finishes(tmp_path: Path):
    """Discovery → gap brief → finish (V3-A exit gate)."""
    envelopes = [
        {
            "run_id": "run-01",
            "status": "completed",
            "brief": "broad discovery",
            "findings": [
                {
                    "claim": "FIFOLock waiter can remain blocked after cancellation",
                    "source_id": "src_000001",
                    "quote": "waiter remains blocked after Cancel",
                }
            ],
            "sources_fetched": [{"source_id": "src_000001", "url": "https://example.org/a"}],
            "usage": {"turns": 5, "searches": 2, "evidence_searches": 0},
        },
        {
            "run_id": "run-02",
            "status": "completed",
            "brief": "trigger conditions",
            "findings": [
                {
                    "claim": "Trigger requires cancel during wait on FIFOLock",
                    "source_id": "src_000002",
                    "quote": "cancel during wait leaves the waiter blocked",
                }
            ],
            "sources_fetched": [{"source_id": "src_000002", "url": "https://example.org/b"}],
            "usage": {"turns": 4, "searches": 1, "evidence_searches": 1},
        },
    ]
    call_i = {"n": 0}

    def mock_conduct(brief: str) -> dict:
        env = envelopes[call_i["n"]]
        call_i["n"] += 1
        return {**env, "brief": brief}

    client = ScriptedSupervisor(
        [
            (
                "conduct_research",
                {
                    "brief": (
                        "Discover cancellation-related lock failures in async runtimes."
                    )
                },
            ),
            (
                "conduct_research",
                {
                    "brief": (
                        "Using earlier campaign evidence, establish the conditions that "
                        "cause a FIFOLock waiter to remain blocked after cancellation. "
                        "Prefer search_evidence before repeating discovery."
                    )
                },
            ),
            (
                "finish_campaign",
                {
                    "seed": {
                        "domain": "Python async runtimes",
                        "problem": (
                            "A FIFOLock waiter can remain blocked after cancellation "
                            "under specific wait conditions."
                        ),
                    },
                    "evidence": [
                        {
                            "claim": "waiter remains blocked",
                            "run_id": "run-01",
                            "source_id": "src_000001",
                            "quote": "waiter remains blocked after Cancel",
                        },
                        {
                            "claim": "trigger during wait",
                            "run_id": "run-02",
                            "source_id": "src_000002",
                            "quote": "cancel during wait leaves the waiter blocked",
                        },
                    ],
                    "status": "ready",
                    "confidence": "medium",
                    "open_gaps": [],
                    "rationale": "Trigger and failure mode are both evidenced.",
                },
            ),
        ]
    )
    out = run_supervisor(
        "Find a constructible cancellation failure",
        campaign_id="asyncio-cancel",
        model="fake",
        client=client,
        conduct_research=mock_conduct,
        max_research_runs=4,
        checkpoint_path=tmp_path / "checkpoint.json",
    )
    assert out["result"]["status"] == "ready"
    assert call_i["n"] == 2
    assert "condition" in client.briefs[1].lower() or "trigger" in client.briefs[1].lower()
    saved = json.loads((tmp_path / "checkpoint.json").read_text())
    assert saved["attempts_used"] == 2
    assert len(saved["supporting_refs"]) >= 1
    # Automatic handoff: budget on the same tool response (no inspect tool).
    tool_msgs = [
        json.loads(m["content"])
        for m in out["transcript"]
        if m.get("role") == "tool"
    ]
    research_handoffs = [m for m in tool_msgs if m.get("ok") and "findings" in m]
    assert len(research_handoffs) == 2
    assert research_handoffs[0]["runs_used"] == 1
    assert research_handoffs[0]["runs_remaining"] == 3
    assert research_handoffs[1]["runs_used"] == 2
    assert research_handoffs[1]["runs_remaining"] == 2


def test_v3a_optional_search_then_finish(tmp_path: Path):
    def mock_conduct(brief: str) -> dict:
        return {
            "run_id": "run-01",
            "status": "completed",
            "brief": brief,
            "findings": [
                {
                    "claim": "lock issue",
                    "source_id": "src_1",
                    "quote": "blocked waiter after cancel path",
                }
            ],
            "sources_fetched": [],
            "usage": {},
        }

    passages = [
        {
            "run_id": "run-01",
            "source_id": "src_1",
            "content_sha256": "abc",
            "captured_at": "2026-01-01T00:00:00Z",
            "start_line": 1,
            "end_line": 2,
            "passage": "blocked waiter after cancel path",
        }
    ]
    client = ScriptedSupervisor(
        [
            ("search_campaign_evidence", {"query": "waiter cancel", "top_k": 3}),
            ("conduct_research", {"brief": "Confirm lock waiter cancellation failure."}),
            (
                "finish_campaign",
                {
                    "seed": {"domain": "async", "problem": "waiter cancel failure"},
                    "evidence": [
                        {
                            "claim": "lock issue",
                            "run_id": "run-01",
                            "source_id": "src_1",
                            "quote": "blocked waiter after cancel path",
                        }
                    ],
                    "status": "ready",
                    "confidence": "high",
                    "open_gaps": [],
                    "rationale": "enough",
                },
            ),
        ]
    )
    out = run_supervisor(
        "objective",
        campaign_id="c1",
        model="fake",
        client=client,
        conduct_research=mock_conduct,
        search_evidence_fn=lambda q, k: passages,
        checkpoint_path=tmp_path / "cp.json",
    )
    assert out["result"]["confidence"] == "high"


def test_v3a_finish_rejects_invalid_payload():
    def mock_conduct(brief: str) -> dict:
        return {
            "run_id": "r1",
            "status": "completed",
            "brief": brief,
            "findings": [],
            "sources_fetched": [],
            "usage": {},
        }

    client = ScriptedSupervisor(
        [
            ("conduct_research", {"brief": "anything"}),
            (
                "finish_campaign",
                {
                    "seed": {"domain": "x"},  # missing problem
                    "evidence": [],
                    "status": "ready",
                    "confidence": "high",
                    "open_gaps": [],
                    "rationale": "x",
                },
            ),
            (
                "finish_campaign",
                {
                    "seed": {"domain": "x", "problem": "y"},
                    "evidence": [],
                    "status": "ready",
                    "confidence": "high",
                    "open_gaps": [],
                    "rationale": "retry ok",
                },
            ),
        ]
    )
    out = run_supervisor(
        "obj",
        campaign_id="c",
        model="fake",
        client=client,
        conduct_research=mock_conduct,
        max_research_runs=4,
    )
    assert out["result"]["seed"]["problem"] == "y"


def test_v3a_raises_without_finish():
    client = ScriptedSupervisor(
        [("conduct_research", {"brief": "x"}) for _ in range(3)]
    )

    def mock_conduct(brief: str) -> dict:
        return {
            "run_id": "r",
            "status": "failed",
            "brief": brief,
            "error": {"kind": "max_turns", "message": "done"},
            "sources_fetched": [],
            "usage": {},
        }

    with pytest.raises(ResearchError, match="finish_campaign"):
        run_supervisor(
            "obj",
            campaign_id="c",
            model="fake",
            client=client,
            conduct_research=mock_conduct,
            max_research_runs=1,
            max_supervisor_turns=2,
            force_finish_on_budget=False,
        )
