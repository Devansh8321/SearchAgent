"""V4-C: construction finish schema, READY rules, same-turn + citation checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent.finish import (
    mandatory_requirement_refs,
    validate_finish_payload,
)
from search_agent.sources import SourceStore
from search_agent.supervisor import run_supervisor
from tests.test_planner_brief import SAMPLE_CHARTER, ScriptedSupervisor


def _coverage_rows(charter, *, mech_status="supported", with_evidence=True):
    rows = []
    for i, _ in enumerate(charter["required_mechanisms"]):
        rows.append(
            {
                "requirement_ref": f"required_mechanisms[{i}]",
                "status": mech_status,
                "assessment": "covered" if mech_status == "supported" else "gap",
                "evidence_indices": [0] if with_evidence and mech_status == "supported" else [],
            }
        )
    for i, _ in enumerate(charter["research_questions"]):
        rows.append(
            {
                "requirement_ref": f"research_questions[{i}]",
                "status": "partial",
                "assessment": "optional gap ok",
                "evidence_indices": [],
            }
        )
    for i, _ in enumerate(charter["requested_materials"]):
        rows.append(
            {
                "requirement_ref": f"requested_materials[{i}]",
                "status": "partial",
                "assessment": "optional",
                "evidence_indices": [],
            }
        )
    for key in charter["constraints"]:
        rows.append(
            {
                "requirement_ref": f"constraints.{key}",
                "status": "supported",
                "assessment": "supplied design constraint",
                "evidence_indices": [],
            }
        )
    return rows


def _v4_finish(*, status="ready", mech_status="supported", evidence=None, materials=None):
    evidence = evidence or [
        {
            "claim": "Chunks own microbatches",
            "run_id": "run-1",
            "source_id": "src_000001",
            "quote": "virtual chunks schedule microbatches across stages",
        }
    ]
    materials = materials or [
        {
            "role": "primary",
            "description": "Framework scheduling source",
            "run_id": "run-1",
            "source_id": "src_000001",
        }
    ]
    return {
        "seed": {
            "domain": "ml_training",
            "problem": "A CPU VPP lifecycle defect after validation transitions.",
        },
        "evidence": evidence,
        "requirement_coverage": _coverage_rows(
            SAMPLE_CHARTER, mech_status=mech_status, with_evidence=True
        ),
        "materials": materials,
        "construction_direction": {
            "professional_goal": "Repair VPP lifecycle divergence on CPU.",
            "initial_state": "Reduced harness with pristine workload.",
            "difficulty_crux": "Stale train/eval across chunks.",
            "intended_work": ["Diagnose", "Patch framework scope"],
            "completion_evidence": ["Trace match within tolerance"],
            "feasibility": "CPU proposed; unverified runtime.",
        },
        "status": status,
        "confidence": "medium",
        "open_gaps": [] if status == "ready" else ["Need more"],
        "rationale": "test",
    }


def test_mandatory_refs_skip_proposed_resources():
    refs = mandatory_requirement_refs(SAMPLE_CHARTER)
    assert "constraints.gpu" in refs
    assert "constraints.proposed_cpu_limit" not in refs
    assert "required_mechanisms[0]" in refs


def test_ready_rejected_when_mechanism_unsupported():
    payload = _v4_finish(mech_status="partial")
    errors = validate_finish_payload(payload, mode="planner", charter=SAMPLE_CHARTER)
    assert any("Cannot report ready: required_mechanisms" in e for e in errors)


def test_schema_errors_are_aggregated_with_field_paths():
    payload = _v4_finish()
    del payload["construction_direction"]["feasibility"]
    del payload["rationale"]
    errors = validate_finish_payload(payload, mode="planner", charter=SAMPLE_CHARTER)
    assert any("construction_direction.feasibility is missing" in e for e in errors)
    assert any("rationale is missing" in e for e in errors)


def test_unknown_ref_and_oob_evidence_index_are_specific():
    payload = _v4_finish()
    payload["requirement_coverage"][0]["requirement_ref"] = "Multiple virtual model chunks"
    payload["requirement_coverage"][1]["evidence_indices"] = [7]
    errors = validate_finish_payload(payload, mode="planner", charter=SAMPLE_CHARTER)
    assert any(
        "Unknown requirement_ref 'Multiple virtual model chunks'" in e
        and "Valid references:" in e
        and "required_mechanisms[0]" in e
        for e in errors
    )
    assert any("references evidence[7]" in e and "valid indices: 0-0" in e for e in errors)
    assert any("Missing requirement_coverage entries:" in e for e in errors)


def test_ready_rejected_without_primary_material():
    payload = _v4_finish(
        materials=[
            {
                "role": "supporting",
                "description": "docs",
                "run_id": "run-1",
                "source_id": "src_000001",
            }
        ]
    )
    errors = validate_finish_payload(payload, mode="planner", charter=SAMPLE_CHARTER)
    assert any("primary" in e for e in errors)


def test_incomplete_allows_partial_mechanisms():
    payload = _v4_finish(status="incomplete_budget", mech_status="partial")
    errors = validate_finish_payload(payload, mode="planner", charter=SAMPLE_CHARTER)
    assert errors == []


def test_same_turn_finish_after_conduct_is_rejected(tmp_path: Path):
    def conduct(brief: str):
        return {
            "run_id": "run-1",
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

    class DualThenFinish(ScriptedSupervisor):
        class Completions(ScriptedSupervisor.Completions):
            def create(self, **kwargs):
                self._outer.i += 1
                if self._outer.i == 1:
                    msg = ScriptedSupervisor._Message(
                        [
                            ScriptedSupervisor._Call(
                                "conduct_research", {"brief": "look"}, cid="c1"
                            ),
                            ScriptedSupervisor._Call(
                                "finish_campaign",
                                _v4_finish(status="incomplete_budget", mech_status="partial"),
                                cid="c2",
                            ),
                        ]
                    )
                else:
                    msg = ScriptedSupervisor._Message(
                        [
                            ScriptedSupervisor._Call(
                                "finish_campaign",
                                _v4_finish(status="incomplete_budget", mech_status="partial"),
                                cid="c3",
                            )
                        ]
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

    client = DualThenFinish([])
    out = run_supervisor(
        charter=SAMPLE_CHARTER,
        campaign_id="same-turn",
        model="fake",
        client=client,
        conduct_research=conduct,
        max_research_runs=2,
        max_supervisor_turns=5,
        checkpoint_path=tmp_path / "st.checkpoint.json",
    )
    tool_msgs = [json.loads(m["content"]) for m in out["transcript"] if m.get("role") == "tool"]
    assert any(
        o.get("ok") is False and "same turn" in str(o.get("error") or "").lower()
        for o in tool_msgs
    )
    assert out["result"]["status"] == "incomplete_budget"


def test_cross_run_citation_check_rejects_bad_quote(tmp_path: Path):
    campaigns = tmp_path / "campaigns"
    runs = tmp_path / "runs"
    run_id = "run-1"
    out_dir = runs / run_id
    store = SourceStore(out_dir / "sources")
    page = "virtual chunks schedule microbatches across stages in this document."
    record = store.add(
        page,
        kind="web_fetch",
        requested_url="https://example.org/vpp",
        final_url="https://example.org/vpp",
    )
    (out_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "out_dir": str(out_dir),
                "purpose": "evidence_collection",
                "outcome": "findings_accepted",
            }
        )
    )
    from search_agent.campaign import CampaignCatalog

    catalog = CampaignCatalog(campaigns)
    catalog.create_campaign("cite-camp")
    catalog.sync_run_from_out_dir(out_dir)
    catalog.attach_run("cite-camp", run_id)
    catalog.close()

    good_quote = "virtual chunks schedule microbatches across stages"
    bad_payload = _v4_finish(
        status="incomplete_budget",
        evidence=[
            {
                "claim": "x",
                "run_id": run_id,
                "source_id": record["source_id"],
                "quote": "this quote is definitely not on the page at all forever",
            }
        ],
        materials=[
            {
                "role": "primary",
                "description": "src",
                "run_id": run_id,
                "source_id": record["source_id"],
            }
        ],
    )
    # Fix coverage evidence_indices for single evidence item
    for row in bad_payload["requirement_coverage"]:
        if row["requirement_ref"].startswith("required_mechanisms"):
            row["status"] = "partial"
            row["evidence_indices"] = []

    def conduct(brief: str):
        return {
            "run_id": run_id,
            "status": "completed",
            "brief": brief,
            "findings": [],
            "investigation_summary": {
                "examined": ["page"],
                "established": "",
                "limitations": "",
            },
            "sources_fetched": [],
            "usage": {},
        }

    client = ScriptedSupervisor(
        [
            ("conduct_research", {"brief": "inspect"}),
            ("finish_campaign", bad_payload),
            (
                "finish_campaign",
                _v4_finish(
                    status="incomplete_budget",
                    mech_status="partial",
                    evidence=[
                        {
                            "claim": "Chunks own microbatches",
                            "run_id": run_id,
                            "source_id": record["source_id"],
                            "quote": good_quote,
                        }
                    ],
                    materials=[
                        {
                            "role": "primary",
                            "description": "src",
                            "run_id": run_id,
                            "source_id": record["source_id"],
                        }
                    ],
                ),
            ),
        ]
    )
    out = run_supervisor(
        charter=SAMPLE_CHARTER,
        campaign_id="cite-camp",
        model="fake",
        client=client,
        conduct_research=conduct,
        max_research_runs=2,
        max_supervisor_turns=6,
        checkpoint_path=tmp_path / "cite.checkpoint.json",
        campaigns_dir=campaigns,
    )
    assert out["result"]["status"] == "incomplete_budget"
    # First finish should have been refused; transcript tool outputs include errors.
    tool_msgs = [m for m in out["transcript"] if m.get("role") == "tool"]
    assert any(
        "quote" in (json.loads(m["content"]).get("errors") or [""])[0].lower()
        for m in tool_msgs
        if json.loads(m["content"]).get("ok") is False
    )
