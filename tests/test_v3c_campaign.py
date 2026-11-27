"""V3-C: real conduct_research + catalog search + sequential dispatch."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from openai.types.chat import ChatCompletion

from search_agent import (
    make_conduct_research,
)
from tests.brief_fixtures import load_brief
from tests.test_agent import ScriptedModel


def _completion_multi(calls: list[tuple[str, dict]]):
    tool_calls = []
    for i, (name, args) in enumerate(calls):
        tool_calls.append(
            {
                "id": f"call-{i}-{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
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
                        "tool_calls": tool_calls,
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
        if callable(step):
            step = step(messages)
        # step is either (name, args) or list[(name, args)] for multi-tool turn
        if isinstance(step, list):
            for name, args in step:
                if name == "conduct_research":
                    self.briefs.append(str(args.get("brief") or ""))
            return _completion_multi(step)
        name, args = step
        if name == "conduct_research":
            self.briefs.append(str(args.get("brief") or ""))
        return _completion_multi([(name, args)])


FINISH_READY = {
    "seed": {
        "domain": "storage formats",
        "problem": "WAL header size is documented as 32 bytes under stated format rules.",
    },
    "evidence": [],
    "status": "ready",
    "confidence": "medium",
    "open_gaps": [],
    "rationale": "sufficient for construction handoff in this fixture",
}


def test_host_provider_log_prefixes_increment(tmp_path: Path, monkeypatch):
    """Host passes research01, research02, … into successive research() calls."""
    prefixes: list[str] = []

    def fake_research(brief, **kwargs):
        prefixes.append(kwargs.get("provider_log_prefix", ""))
        run_id = kwargs["run_id"]
        out_dir = Path(kwargs["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run.json").write_text(
            json.dumps({"run_id": run_id, "outcome": "seed_accepted"})
        )
        return {
            "task": brief,
            "purpose": "evidence_collection",
            "findings": [],
            "model": "fake",
            "run_id": run_id,
        }

    monkeypatch.setattr("search_agent.host.research", fake_research)
    conduct = make_conduct_research(
        planner_brief=load_brief(),
        campaign_id="pfx",
        campaigns_dir=tmp_path / "campaigns",
        runs_dir=tmp_path / "runs",
        model="fake",
        client=ScriptedModel([]),
        research_kwargs={"auto_embedder": False},
    )
    conduct("first brief")
    conduct("second brief")
    assert prefixes == ["research01", "research02"]


