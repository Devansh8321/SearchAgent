"""V4-A: condensed planner brief intake and dual-mode supervisor entry."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from search_agent.planner import load_planner_brief_schema, validate_planner_brief
from search_agent.supervisor import run_supervisor


SAMPLE_CHARTER = {
    "domain": "ml_training",
    "task_family": "vpp_loss_divergence",
    "search_goal": "Find materials for a CPU-only VPP divergence task.",
    "required_mechanisms": [
        "Multiple virtual model chunks",
        "Repeated validation-to-training transitions",
    ],
    "research_questions": [
        "Which implementations demonstrate virtual-stage ownership?",
    ],
    "requested_materials": [
        "Relevant source files pinned to a revision",
    ],
    "constraints": {
        "gpu": False,
        "proposed_cpu_limit": 4,
        "material_kind": "faithful_reduction",
        "extra_custom_key": "preserved",
    },
}


def test_planner_brief_schema_accepts_issue1_shape():
    schema = load_planner_brief_schema()
    jsonschema.validate(SAMPLE_CHARTER, schema)
    out = validate_planner_brief(SAMPLE_CHARTER)
    assert out["constraints"]["extra_custom_key"] == "preserved"
    assert out is not SAMPLE_CHARTER


def test_planner_brief_rejects_missing_domain():
    bad = dict(SAMPLE_CHARTER)
    del bad["domain"]
    with pytest.raises(jsonschema.ValidationError):
        validate_planner_brief(bad)


def _finish_payload(*, planner: bool = False):
    base = {
        "seed": {"domain": "ml_training", "problem": "A concrete VPP lifecycle defect."},
        "evidence": [],
        "status": "incomplete_budget",
        "confidence": "low",
        "open_gaps": ["Need more evidence"],
        "rationale": "Budget smoke",
    }
    if not planner:
        return base
    coverage = []
    for i, _ in enumerate(SAMPLE_CHARTER["required_mechanisms"]):
        coverage.append(
            {
                "requirement_ref": f"required_mechanisms[{i}]",
                "status": "partial",
                "assessment": "incomplete",
                "evidence_indices": [],
            }
        )
    for i, _ in enumerate(SAMPLE_CHARTER["research_questions"]):
        coverage.append(
            {
                "requirement_ref": f"research_questions[{i}]",
                "status": "not_established",
                "assessment": "incomplete",
                "evidence_indices": [],
            }
        )
    for i, _ in enumerate(SAMPLE_CHARTER["requested_materials"]):
        coverage.append(
            {
                "requirement_ref": f"requested_materials[{i}]",
                "status": "not_established",
                "assessment": "incomplete",
                "evidence_indices": [],
            }
        )
    for key in SAMPLE_CHARTER["constraints"]:
        coverage.append(
            {
                "requirement_ref": f"constraints.{key}",
                "status": "supported",
                "assessment": "supplied",
                "evidence_indices": [],
            }
        )
    base.update(
        {
            "requirement_coverage": coverage,
            "materials": [],
            "construction_direction": {
                "professional_goal": "",
                "initial_state": "",
                "difficulty_crux": "",
                "intended_work": [],
                "completion_evidence": [],
                "feasibility": "incomplete",
            },
        }
    )
    return base


class ScriptedSupervisor:
    def __init__(self, steps):
        self.steps = list(steps)
        self.i = 0

    class _Usage:
        prompt_tokens = 1
        completion_tokens = 1

    class _Choice:
        def __init__(self, message):
            self.message = message

    class _Message:
        def __init__(self, tool_calls):
            self.tool_calls = tool_calls
            self.content = None

        def model_dump(self, exclude_none=True):
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": c.function.arguments,
                        },
                    }
                    for c in self.tool_calls
                ],
            }

    class _Fn:
        def __init__(self, name, arguments):
            self.name = name
            self.arguments = arguments

    class _Call:
        def __init__(self, name, arguments, cid="call-1"):
            self.id = cid
            self.function = ScriptedSupervisor._Fn(name, json.dumps(arguments))

    class Completions:
        def __init__(self, outer):
            self._outer = outer

        def create(self, **kwargs):
            step = self._outer.steps[self._outer.i]
            self._outer.i += 1
            name, args = step
            msg = ScriptedSupervisor._Message(
                [ScriptedSupervisor._Call(name, args, cid=f"c{self._outer.i}")]
            )
            return type(
                "R",
                (),
                {
                    "choices": [ScriptedSupervisor._Choice(msg)],
                    "usage": ScriptedSupervisor._Usage(),
                },
            )()

    @property
    def chat(self):
        return type("Chat", (), {"completions": self.Completions(self)})()


def test_run_supervisor_legacy_string_objective_still_works(tmp_path: Path):
    def conduct(brief: str):
        return {
            "run_id": "run-legacy",
            "status": "completed",
            "brief": brief,
            "findings": [],
            "investigation_summary": {
                "examined": [],
                "established": "",
                "limitations": "none",
            },
            "sources_fetched": [],
            "usage": {},
        }

    client = ScriptedSupervisor(
        [
            ("conduct_research", {"brief": "look for WAL docs"}),
            ("finish_campaign", _finish_payload()),
        ]
    )
    out = run_supervisor(
        "Find a WAL durability problem.",
        campaign_id="legacy-camp",
        model="fake",
        client=client,
        conduct_research=conduct,
        max_research_runs=2,
        max_supervisor_turns=5,
        checkpoint_path=tmp_path / "legacy.checkpoint.json",
    )
    assert out["objective"] == "Find a WAL durability problem."
    assert out["result"]["mode"] == "legacy"
    assert "charter" not in out["result"]


def test_run_supervisor_charter_mode_persists_and_opens_with_charter(tmp_path: Path):
    seen = {}

    def conduct(brief: str):
        return {
            "run_id": "run-v4",
            "status": "completed",
            "brief": brief,
            "findings": [],
            "investigation_summary": {
                "examined": ["docs"],
                "established": "nothing yet",
                "limitations": "",
            },
            "sources_fetched": [],
            "usage": {},
        }

    client = ScriptedSupervisor(
        [
            ("conduct_research", {"brief": "inspect VPP scheduling"}),
            ("finish_campaign", _finish_payload(planner=True)),
        ]
    )
    out = run_supervisor(
        charter=SAMPLE_CHARTER,
        campaign_id="v4-camp",
        model="fake",
        client=client,
        conduct_research=conduct,
        max_research_runs=2,
        max_supervisor_turns=5,
        checkpoint_path=tmp_path / "v4.checkpoint.json",
    )
    assert out["result"]["mode"] == "planner"
    assert out["result"]["charter"]["task_family"] == "vpp_loss_divergence"
    assert out["objective"] == SAMPLE_CHARTER["search_goal"]
    opening = json.loads(out["transcript"][1]["content"])
    assert opening["mode"] == "planner"
    assert opening["planner_charter"]["domain"] == "ml_training"
    ck = json.loads((tmp_path / "v4.checkpoint.json").read_text())
    assert ck["charter"]["constraints"]["extra_custom_key"] == "preserved"
    seen["ok"] = True
    assert seen["ok"]


def test_run_supervisor_rejects_charter_checkpoint_mismatch(tmp_path: Path):
    ck = tmp_path / "mismatch.checkpoint.json"
    ck.write_text(
        json.dumps(
            {
                "campaign_id": "v4-camp",
                "objective": SAMPLE_CHARTER["search_goal"],
                "mode": "planner",
                "charter": {**SAMPLE_CHARTER, "domain": "other"},
                "attempts_used": 0,
                "attempts_max": 2,
                "briefs": [],
                "run_envelopes": [],
                "assessment": "not_started",
            }
        )
    )

    def conduct(brief: str):
        raise AssertionError("should not run")

    client = ScriptedSupervisor([])
    with pytest.raises(ValueError, match="charter"):
        run_supervisor(
            charter=SAMPLE_CHARTER,
            campaign_id="v4-camp",
            model="fake",
            client=client,
            conduct_research=conduct,
            checkpoint_path=ck,
            max_supervisor_turns=1,
        )
