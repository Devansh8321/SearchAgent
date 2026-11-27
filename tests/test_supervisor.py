"""V5.1 supervisor entry contract: frozen brief, trusted storage, tool surface, prompt.

The full draft -> quality review -> finish flow is covered in
``test_v5_quality_review.py`` and ``test_v5a_probes.py``. These tests cover the entry
point: what the supervisor refuses before any provider call and what it shows the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent.planner import PlannerBriefError, requirement_id
from search_agent.supervisor import (
    SUPERVISOR_SYSTEM_V5,
    mission_statement,
    run_supervisor,
    supervisor_tools,
)
from tests.brief_fixtures import load_brief
from tests.supervisor_fakes import CallableSupervisor

V51_TOOLS = {
    "conduct_research",
    "search_campaign_evidence",
    "get_research_record",
    "list_research_records",
    "draft_campaign",
    "submit_quality_review",
    "finish_campaign",
}


def _noop_research(_brief: str) -> dict:
    return {"run_id": "run_unused", "status": "completed"}


def test_supervisor_tool_surface_is_the_v51_gate():
    names = {t["function"]["name"] for t in supervisor_tools()}
    assert names == V51_TOOLS


def test_supervisor_prompt_names_the_frozen_brief_and_gate():
    assert "planner brief" in SUPERVISOR_SYSTEM_V5
    assert "requirement inventory" in SUPERVISOR_SYSTEM_V5
    assert "submit_quality_review" in SUPERVISOR_SYSTEM_V5
    assert "finish_campaign" in SUPERVISOR_SYSTEM_V5


def test_mission_statement_is_scope_and_professional_goal():
    brief = load_brief("vpp-training")
    text = mission_statement(brief)
    assert text == f"{brief['scope']}\n\n{brief['professional_goal']}"


def test_planner_brief_is_required_keyword():
    with pytest.raises(TypeError):
        run_supervisor(
            campaign_id="c",
            model="fake",
            client=CallableSupervisor([]),
            conduct_research=_noop_research,
        )


def test_free_text_objective_is_no_longer_accepted(tmp_path: Path):
    with pytest.raises(TypeError):
        run_supervisor(  # type: ignore[call-arg]
            "Find a WAL header problem",
            campaign_id="c",
            model="fake",
            client=CallableSupervisor([]),
            conduct_research=_noop_research,
            campaigns_dir=tmp_path / "campaigns",
        )


def test_condensed_brief_is_refused_before_any_provider_call(tmp_path: Path):
    condensed = {
        "domain": "ml_training",
        "task_family": "vpp_loss_divergence",
        "search_goal": "Find materials.",
        "required_mechanisms": ["x"],
        "research_questions": ["y"],
        "requested_materials": ["z"],
        "constraints": {},
    }
    client = CallableSupervisor([])
    with pytest.raises(PlannerBriefError, match="condensed"):
        run_supervisor(
            planner_brief=condensed,
            campaign_id="c",
            model="fake",
            client=client,
            conduct_research=_noop_research,
            campaigns_dir=tmp_path / "campaigns",
        )
    assert client.seen_tools == []


def test_trusted_storage_is_required_for_fail_closed_provenance(tmp_path: Path):
    client = CallableSupervisor([])
    with pytest.raises(ValueError, match="campaigns_dir"):
        run_supervisor(
            planner_brief=load_brief("vpp-training"),
            campaign_id="c",
            model="fake",
            client=client,
            conduct_research=_noop_research,
        )
    assert client.seen_tools == []


def test_existing_checkpoint_is_refused(tmp_path: Path):
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps({"campaign_id": "c"}))
    client = CallableSupervisor([])
    with pytest.raises(ValueError, match="checkpoint resume is not supported"):
        run_supervisor(
            planner_brief=load_brief("vpp-training"),
            campaign_id="c",
            model="fake",
            client=client,
            conduct_research=_noop_research,
            campaigns_dir=tmp_path / "campaigns",
            checkpoint_path=checkpoint,
        )
    assert client.seen_tools == []


def test_opening_context_carries_frozen_hash_and_full_inventory(tmp_path: Path):
    brief = load_brief("vpp-training")
    captured: dict = {}

    def capture_then_stop(messages):
        captured["opening"] = json.loads(messages[1]["content"])
        return "list_research_records", {"record_type": "execution", "limit": 1}

    run_supervisor(
        planner_brief=brief,
        campaign_id="c-open",
        model="fake",
        client=CallableSupervisor([capture_then_stop, capture_then_stop]),
        conduct_research=_noop_research,
        max_supervisor_turns=1,
        review_tail_turns=1,
        campaigns_dir=tmp_path / "campaigns",
        return_unvalidated_on_exhaustion=True,
    )
    opening = captured["opening"]
    assert opening["planner_brief"] == brief
    assert len(opening["requirement_inventory"]) == 19
    refs = {r["requirement_ref"] for r in opening["requirement_inventory"]}
    assert requirement_id("/scope") in refs
    assert len(opening["planner_brief_sha256"]) == 64


def test_host_refuses_a_kickoff_with_a_different_brief_hash(tmp_path: Path):
    from search_agent.host import make_conduct_research

    conduct = make_conduct_research(
        campaign_id="c-hash",
        campaigns_dir=tmp_path / "campaigns",
        runs_dir=tmp_path / "runs",
        model="fake",
        client=CallableSupervisor([]),
        planner_brief=load_brief("vpp-training"),
    )
    conduct.set_kickoff_context({"planner_brief_sha256": "0" * 64})
    with pytest.raises(ValueError, match="does not match the frozen research brief"):
        conduct("Establish the mechanism.")
    assert not (tmp_path / "runs").exists()


def test_supervisor_kickoff_carries_the_frozen_hash_to_the_host(tmp_path: Path):
    from search_agent.planner import canonical_brief_sha256

    brief = load_brief("vpp-training")
    seen: dict = {}

    class RecordingConduct:
        def __call__(self, _brief: str) -> dict:
            return {"run_id": "run_unused", "status": "completed"}

        def set_kickoff_context(self, context):
            seen.update(context)

    run_supervisor(
        planner_brief=brief,
        campaign_id="c-kick",
        model="fake",
        client=CallableSupervisor(
            [("conduct_research", {"brief": "Establish the mechanism."}),
             ("list_research_records", {"record_type": "execution", "limit": 1}),
             ("list_research_records", {"record_type": "execution", "limit": 1})]
        ),
        conduct_research=RecordingConduct(),
        max_supervisor_turns=2,
        review_tail_turns=1,
        campaigns_dir=tmp_path / "campaigns",
        return_unvalidated_on_exhaustion=True,
    )
    assert seen["planner_brief_sha256"] == canonical_brief_sha256(brief)
