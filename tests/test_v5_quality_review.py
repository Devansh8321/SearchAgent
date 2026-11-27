"""Full-V5 host gate: draft -> quality review -> finalize (V5 final acceptance).

Deterministic tests with a scripted fake client. Each scripted response may contain
several tool calls to exercise same-response guards. No LLM, no network.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_v5bc_contract import _v5_payload

from search_agent.agent import ResearchError
from search_agent.campaign import CampaignCatalog
from search_agent.finish import verify_campaign_output
from search_agent.planner import canonical_brief_sha256
from search_agent.probes import ExecutionStore
from search_agent.quality_gate import (
    CANDIDATE_ID,
    DRAFT_TOOL,
    FINISH_TOOL,
    PHASE_FINALIZE,
    PHASE_QUALITY_REVIEW,
    PHASE_REVISION,
    REVIEW_DIMENSIONS,
    REVIEW_TOOL,
    QualityGate,
    honest_nonready,
)
from search_agent.sources import SourceStore
from search_agent.supervisor import (
    SUPERVISOR_QUALITY_REVIEW,
    SUPERVISOR_SYSTEM_V5,
    run_supervisor,
    supervisor_tools,
)
from tests.brief_fixtures import load_brief

SAMPLE_CHARTER = load_brief("vpp-training")

# ---------------------------------------------------------------------------
# Fixtures and fakes
# ---------------------------------------------------------------------------


class ScriptedClient:
    """Each scripted response is a list of (tool_name, args) calls in one model turn.

    A response may also be ``(calls, finish_reason)``. Requests are recorded. When the
    script runs out, the last response repeats (the turn budget then ends the loop).
    """

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[dict] = []
        self._i = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(dict(kwargs))
        step = self.responses[min(self._i, len(self.responses) - 1)]
        self._i += 1
        finish_reason = "tool_calls"
        if isinstance(step, tuple):
            step, finish_reason = step
        calls = []
        for idx, (name, args) in enumerate(step):
            raw = args if isinstance(args, str) else json.dumps(args)
            calls.append(
                SimpleNamespace(
                    id=f"sc_{self._i}_{idx}",
                    type="function",
                    function=SimpleNamespace(name=name, arguments=raw),
                )
            )
        msg = SimpleNamespace(
            role="assistant",
            content=None,
            tool_calls=calls,
            model_dump=lambda **_kw: {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.function.name, "arguments": c.function.arguments},
                    }
                    for c in calls
                ],
            },
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def _review(
    revision: int,
    decision: str = "pass",
    *,
    research: bool = False,
    gap: str = "",
    critical_dim: str | None = None,
    candidate_id: str = CANDIDATE_ID,
) -> dict:
    rows = []
    for dim in REVIEW_DIMENSIONS:
        level = "critical_issue" if dim == critical_dim else "adequate"
        rows.append(
            {
                "dimension": dim,
                "assessment": level,
                "finding": f"{dim} reviewed for revision {revision}.",
                "evidence_refs": [],
                "recommended_action": "",
            }
        )
    return {
        "candidate_id": candidate_id,
        "revision": revision,
        "decision": decision,
        "assessments": rows,
        "additional_research_needed": research,
        "research_gap": gap,
        "summary": f"Review of revision {revision}: decision {decision}.",
    }


FINISH_REF_1 = {"candidate_id": CANDIDATE_ID, "revision": 1}
FINISH_REF_2 = {"candidate_id": CANDIDATE_ID, "revision": 2}


@pytest.fixture()
def vpp_campaign(tmp_path: Path):
    """Real source and probe records so finalization can verify citations."""
    campaigns_dir = tmp_path / "campaigns"
    run_dir = tmp_path / "runs" / "run-v5-1"
    srec = SourceStore(run_dir / "sources").add(
        "Virtual pipeline schedules keep separate train/eval state per model chunk "
        "across validation.",
        kind="web_fetch",
        requested_url="https://docs.example.org/vpp",
        final_url="https://docs.example.org/vpp",
    )
    erec = ExecutionStore(run_dir / "executions", run_id="run-v5-1").add(
        "python3 -c \"print('deterministic: True')\"",
        {
            "status": "completed",
            "exit_code": 0,
            "segments": ["deterministic: True\n"],
            "total_bytes": 20,
            "retained_bytes": 20,
            "omitted_bytes": 0,
            "capture_truncated": False,
            "sandbox_env": {"image": "python:3.12-bookworm"},
        },
        tool_call_id="tc_1",
    )
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": "run-v5-1",
                "outcome": "findings_accepted",
                "contract_version": "5.1",
                "sandbox_env": {"image": "python:3.12-bookworm"},
            }
        )
    )
    cat = CampaignCatalog(campaigns_dir)
    cat.create_campaign("camp-v5")
    cat.sync_run_from_out_dir(run_dir)
    cat.attach_run("camp-v5", "run-v5-1")
    cat.close()

    envelope = {
        "run_id": "run-v5-1",
        "status": "completed",
        "brief": "Investigate VPP train/eval state and CPU determinism.",
        "findings": [
            {
                "claim": "VPP maintains per-chunk train/eval state",
                "source_id": srec["source_id"],
                "quote": "separate train/eval state per model chunk",
            }
        ],
        "local_probes": [
            {
                "execution_id": erec["execution_id"],
                "output_quote": "deterministic: True",
                "claim": "Seeded CPU probe was deterministic.",
                "limitations": ["Small sandbox check only."],
            }
        ],
        "sources_fetched": [{"source_id": srec["source_id"], "url": srec["url"]}],
        "executions_recorded": [
            {"execution_id": erec["execution_id"], "status": "completed", "exit_code": 0}
        ],
        "usage": {},
    }

    def conduct(_brief: str):
        return copy.deepcopy(envelope)

    bad = _v5_payload(
        SAMPLE_CHARTER,
        status="ready",
        material_kind="faithful_reduction",
        evidence=[
            {
                "run_id": "run-v5-1",
                "source_id": srec["source_id"],
                "quote": "separate train/eval state per model chunk",
                "claim": "VPP tracks train/eval state per model chunk.",
            }
        ],
        local_probes=[
            {
                "run_id": "run-v5-1",
                "execution_id": erec["execution_id"],
                "output_quote": "deterministic:  True",  # extra space -> rejected at finish
                "claim": "CPU determinism observed.",
                "limitations": ["Sandbox only."],
            }
        ],
    )
    good = copy.deepcopy(bad)
    good["local_probes"][0]["output_quote"] = "deterministic: True"
    good["requirement_coverage"][0]["basis"] = "evidence"
    good["requirement_coverage"][0]["evidence_indices"] = [0]
    good["resource_proposal"]["basis"] = "observed_probe"
    good["resource_proposal"]["probe_indices"] = [0]
    # A genuinely different canonical payload, for revision 2 tests.
    good_v2 = copy.deepcopy(good)
    good_v2["seed"]["title"] = good["seed"]["title"] + " (revised after review)"
    return SimpleNamespace(
        campaigns_dir=campaigns_dir, conduct=conduct, bad=bad, good=good, good_v2=good_v2
    )


def _run(tmp_path, env, responses, **overrides):
    kwargs = dict(
        planner_brief=SAMPLE_CHARTER,
        campaign_id="camp-v5",
        model="fake",
        client=ScriptedClient(responses),
        conduct_research=env.conduct,
        max_research_runs=3,
        max_supervisor_turns=6,
        review_tail_turns=4,
        campaigns_dir=env.campaigns_dir,
        return_unvalidated_on_exhaustion=True,
    )
    kwargs.update(overrides)
    return run_supervisor(**kwargs)


def _tool_results(out, name=None):
    """Tool outputs in call order, with the tool name of each."""
    names: dict[str, str] = {}
    results = []
    for msg in out["transcript"]:
        if msg.get("role") == "assistant":
            for call in msg.get("tool_calls") or []:
                names[call["id"]] = call["function"]["name"]
        if msg.get("role") == "tool":
            tool = names.get(msg.get("tool_call_id"), "")
            if name is None or tool == name:
                results.append(json.loads(msg["content"]))
    return results


def _user_texts(out):
    return [m["content"] for m in out["transcript"] if m.get("role") == "user"]


# ---------------------------------------------------------------------------
# Deterministic host behavior (end to end with real validation)
# ---------------------------------------------------------------------------


def test_single_sufficient_run_reaches_approval(tmp_path, vpp_campaign):
    """One research run is enough: no minimum attempt quota is enforced."""
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Establish VPP train/eval mechanism."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    assert out["validated"] is True
    assert out["progress"]["attempts_used"] == 1
    assert out["usage"]["turns"] == 4
    assert out["result"]["quality_review_binding"]["decision"] == "pass"
    assert out["result"]["quality_review_binding"]["revision"] == 1
    assert out["quality_gate"]["phase"] == PHASE_FINALIZE
    finished = out["result"]
    assert finished["contract_version"] == "5.1"
    assert finished["planner_brief_sha256"] == canonical_brief_sha256(SAMPLE_CHARTER)
    assert len(finished["verified_sources"]) == 1
    assert len(finished["verified_probes"]) == 1
    assert finished["target_environment"]["preflight_status"] == "not_performed"
    assert finished["target_environment"]["target_image"] == (
        SAMPLE_CHARTER["environment_contract"]["base_image"]
    )
    assert finished["research_environment"]["distinct_images"] == ["python:3.12-bookworm"]
    assert finished["run_config"] == {
        "max_research_runs": 3,
        "max_supervisor_turns": 6,
        "review_tail_turns": 4,
    }
    history = finished["same_brief_history"]
    assert history["brief_sha256"] == canonical_brief_sha256(SAMPLE_CHARTER)
    assert history["prior_campaign_ids"] == []
    assert history["rejected"] == []
    # Exposure accounting: nothing was shown because there was no prior campaign.
    assert history["comparison_campaign_count"] == 0
    assert history["prompt_contributing_campaign_ids"] == []
    saved = tmp_path / "single.json"
    saved.write_text(json.dumps(out, indent=2))
    assert verify_campaign_output(saved, vpp_campaign.campaigns_dir) == []

    tampered = copy.deepcopy(out)
    tampered["result"]["planner_brief_sha256"] = "0" * 64
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered, indent=2))
    assert any(
        "planner_brief_sha256 mismatch" in e
        for e in verify_campaign_output(tampered_path, vpp_campaign.campaigns_dir)
    )


def test_repair_after_failed_finalization_requires_fresh_review(tmp_path, vpp_campaign):
    """Final validation failure routes to revision; the new revision needs its own review."""
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP determinism."})],
            [(DRAFT_TOOL, vpp_campaign.bad)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],  # fails: probe quote is not an exact substring
            [(FINISH_TOOL, FINISH_REF_1)],  # denied: phase is revision
            [(DRAFT_TOOL, vpp_campaign.good)],  # revision 2
            [(FINISH_TOOL, FINISH_REF_2)],  # denied: revision 2 not yet reviewed
            [(REVIEW_TOOL, _review(2, "pass"))],
            [(FINISH_TOOL, FINISH_REF_2)],
        ],
        max_supervisor_turns=8,
        review_tail_turns=4,
    )
    finish_results = _tool_results(out, FINISH_TOOL)
    assert finish_results[0]["ok"] is False
    assert any("output_quote" in e for e in finish_results[0]["errors"])
    assert "not available in phase 'revision'" in finish_results[1]["error"]
    assert "not available in phase 'quality_review'" in finish_results[2]["error"]
    assert finish_results[3]["ok"] is True
    assert out["validated"] is True
    assert out["result"]["quality_review_binding"]["revision"] == 2
    assert out["quality_gate"]["revision"] == 2


def test_finish_before_review_and_wrong_phase_calls_are_denied(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(FINISH_TOOL, FINISH_REF_1)],  # denied: no review yet
            [(DRAFT_TOOL, vpp_campaign.good)],  # denied: a review is required first
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    denied_finish = _tool_results(out, FINISH_TOOL)[0]
    assert denied_finish["ok"] is False
    assert "not available in phase 'quality_review'" in denied_finish["error"]
    assert out["validated"] is True


def test_research_and_draft_cannot_both_succeed_in_one_response(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [
                ("conduct_research", {"brief": "Investigate VPP."}),
                (DRAFT_TOOL, vpp_campaign.good),
            ],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    first_turn = _tool_results(out)[:2]
    assert first_turn[0]["ok"] is True  # research ran
    assert first_turn[1]["ok"] is False
    assert "only one phase-changing tool" in first_turn[1]["error"]
    assert out["validated"] is True


def test_two_drafts_in_one_response_second_is_denied(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good), (DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    drafts = _tool_results(out, DRAFT_TOOL)
    assert drafts[0]["ok"] is True and drafts[0]["revision"] == 1
    assert drafts[1]["ok"] is False
    assert "only one phase-changing tool" in drafts[1]["error"]
    assert out["validated"] is True


def test_stale_mismatched_and_unsafe_reviews_are_rejected(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(2, "pass"))],  # stale revision
            [(REVIEW_TOOL, _review(1, "pass", critical_dim="causal_and_evidence"))],
            [(REVIEW_TOOL, _review(1, "pass", research=True, gap="Check the mechanism."))],
            [(REVIEW_TOOL, _review(1, "pass"))],  # the valid review
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    reviews = _tool_results(out, REVIEW_TOOL)
    assert reviews[0]["ok"] is False and any("stale" in e for e in reviews[0]["errors"])
    assert reviews[1]["ok"] is False and any("critical_issue" in e for e in reviews[1]["errors"])
    assert reviews[2]["ok"] is False and any(
        "pass cannot be combined" in e for e in reviews[2]["errors"]
    )
    assert reviews[3]["ok"] is True
    assert out["validated"] is True


def test_identical_resubmission_keeps_revision_but_needs_fresh_review(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "revise"))],
            [(DRAFT_TOOL, vpp_campaign.good)],  # identical canonical payload
            [(FINISH_TOOL, FINISH_REF_1)],  # denied: the identical draft still needs review
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    drafts = _tool_results(out, DRAFT_TOOL)
    assert drafts[1]["ok"] is True and drafts[1]["revision"] == 1
    assert "not available in phase 'quality_review'" in _tool_results(out, FINISH_TOOL)[0]["error"]
    assert out["validated"] is True
    assert out["quality_gate"]["revision"] == 1


def test_malformed_drafts_preserve_last_valid_revision(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "revise"))],
            [(DRAFT_TOOL, {})],  # empty
            ([(DRAFT_TOOL, '{"seed": {"title": "cut')], "length"),  # truncated
            [(DRAFT_TOOL, {"seed": {}})],  # structurally invalid
            # Same canonical payload as revision 1: reuses revision 1 and needs review.
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
        max_supervisor_turns=8,
    )
    drafts = _tool_results(out, DRAFT_TOOL)
    assert drafts[1]["ok"] is False and drafts[1]["error_code"] == "EMPTY_FINISH_PAYLOAD"
    assert drafts[2]["ok"] is False and drafts[2]["error_code"] == "OUTPUT_TRUNCATED"
    assert drafts[3]["ok"] is False and drafts[3]["errors"]
    assert drafts[3]["last_valid_revision"] == 1
    assert out["validated"] is True
    assert out["quality_gate"]["revision"] == 1


def test_research_reopen_permitted_by_budget_and_recorded(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [
                (
                    REVIEW_TOOL,
                    _review(
                        1,
                        "revise",
                        research=True,
                        gap="Does selective restoration produce loss divergence?",
                    ),
                )
            ],
            [("conduct_research", {"brief": "Targeted: selective restoration experiment."})],
            [(DRAFT_TOOL, vpp_campaign.good_v2)],  # revision 2
            [(REVIEW_TOOL, _review(2, "pass"))],
            [(FINISH_TOOL, FINISH_REF_2)],
        ],
        max_research_runs=3,
        max_supervisor_turns=6,
        review_tail_turns=4,
    )
    assert out["progress"]["attempts_used"] == 2
    research_calls = [
        m for m in out["transcript"] if m.get("role") == "tool" and "runs_remaining" in m["content"]
    ]
    assert len(research_calls) == 2
    review_result = _tool_results(out, REVIEW_TOOL)[0]
    assert review_result["next_phase"] == "research"
    assert review_result["research_permitted"] is True
    assert out["validated"] is True


def test_research_request_not_permitted_outside_ordinary_turns(tmp_path, vpp_campaign):
    """A review at the ordinary boundary cannot reopen research into the protected tail."""
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "revise", research=True, gap="More evidence."))],
            [(DRAFT_TOOL, vpp_campaign.good_v2)],
            [(REVIEW_TOOL, _review(2, "pass"))],
            [(FINISH_TOOL, FINISH_REF_2)],
        ],
        max_supervisor_turns=3,
        review_tail_turns=4,
    )
    review_result = _tool_results(out, REVIEW_TOOL)[0]
    assert review_result["research_permitted"] is False
    assert review_result["next_phase"] == "revision"
    assert "not permitted" in review_result["note"]
    assert _tool_results(out, DRAFT_TOOL)[1]["revision"] == 2
    assert out["validated"] is True


def test_tail_forbids_research_and_closes_investigation(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [("conduct_research", {"brief": "Second investigation."})],  # ordinary: allowed
            [("conduct_research", {"brief": "Third, in the tail."})],  # tail: denied
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
        max_supervisor_turns=2,
        review_tail_turns=4,
        max_research_runs=3,
    )
    research = _tool_results(out, "conduct_research")
    assert research[0]["ok"] is True
    assert research[1]["ok"] is True
    assert research[2]["ok"] is False
    assert "not available in phase 'research'" in research[2]["error"]
    assert out["progress"]["attempts_used"] == 2
    assert out["validated"] is True


def test_tail_exhaustion_fails_closed_without_approval(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "revise"))],
        ],
        max_supervisor_turns=1,
        review_tail_turns=2,
    )
    assert out["validated"] is False
    assert out["output_contract_incomplete"] is True
    assert out["quality_gate"]["phase"] == PHASE_REVISION
    assert out["result"].get("status") != "ready" or out["result"].get("validated") is False


def test_tail_exhaustion_raises_without_opt_in(tmp_path, vpp_campaign):
    with pytest.raises(ResearchError):
        _run(
            tmp_path,
            vpp_campaign,
            [
                [("conduct_research", {"brief": "Investigate VPP."})],
                [(DRAFT_TOOL, vpp_campaign.good)],
            ],
            max_supervisor_turns=1,
            review_tail_turns=1,
            return_unvalidated_on_exhaustion=False,
        )


def test_full_v5_checkpoint_resume_is_rejected(tmp_path, vpp_campaign):
    ckpt = tmp_path / "v5.checkpoint.json"
    ckpt.write_text(json.dumps({"campaign_id": "camp-v5", "contract_version": "5.0"}))
    with pytest.raises(ValueError, match="checkpoint resume is not supported"):
        _run(
            tmp_path,
            vpp_campaign,
            [[("conduct_research", {"brief": "x"})]],
            checkpoint_path=ckpt,
        )


def test_checkpoint_records_gate_state(tmp_path, vpp_campaign):
    ckpt = tmp_path / "gate.checkpoint.json"
    _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
        checkpoint_path=ckpt,
    )
    saved = json.loads(ckpt.read_text())
    gate = saved["quality_gate"]
    assert gate["revision"] == 1
    assert gate["candidate"]["seed"]["title"]
    assert gate["reviews"][0]["decision"] == "pass"
    assert gate["fingerprint"]


def test_host_notices_are_injected_after_handoff_draft_and_review(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    texts = _user_texts(out)
    assert any("Assess this handoff before choosing your next action" in t for t in texts)
    assert any(t.startswith(SUPERVISOR_QUALITY_REVIEW.split("\n")[0]) for t in texts)
    assert any("approved for finalization" in t for t in texts)


def test_full_v5_system_prompt_and_tools_describe_gate(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [[("conduct_research", {"brief": "Investigate VPP."})]],
        max_supervisor_turns=1,
        review_tail_turns=1,
    )
    assert out["transcript"][0]["content"] == SUPERVISOR_SYSTEM_V5
    assert "PROGRESSIVE RESEARCH DELEGATION" in SUPERVISOR_SYSTEM_V5
    assert "DELEGATION AND PROPORTIONAL RESEARCH" not in SUPERVISOR_SYSTEM_V5
    tools = {
        t["function"]["name"]: t["function"]
        for t in supervisor_tools()
    }
    assert {DRAFT_TOOL, REVIEW_TOOL, FINISH_TOOL} <= set(tools)
    assert tools[FINISH_TOOL]["parameters"]["required"] == ["candidate_id", "revision"]
    assert set(tools[FINISH_TOOL]["parameters"]["properties"]) == {"candidate_id", "revision"}


def test_v5_tools_offered_match_phase(vpp_campaign, tmp_path):
    client = ScriptedClient(
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ]
    )
    _run(tmp_path, vpp_campaign, [], client=client)
    offered = [sorted(t["function"]["name"] for t in req["tools"]) for req in client.requests]
    assert DRAFT_TOOL in offered[0] and REVIEW_TOOL not in offered[0]
    assert REVIEW_TOOL in offered[2] and DRAFT_TOOL not in offered[2]
    assert FINISH_TOOL in offered[3] and REVIEW_TOOL not in offered[3]


def test_offline_verify_detects_seed_changed_after_review(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    saved = tmp_path / "bound.json"
    saved.write_text(json.dumps(out, indent=2))
    assert verify_campaign_output(saved, vpp_campaign.campaigns_dir) == []
    tampered = copy.deepcopy(out)
    tampered["result"]["seed"]["title"] = "A title changed after review"
    bad_path = tmp_path / "tampered.json"
    bad_path.write_text(json.dumps(tampered, indent=2))
    errs = verify_campaign_output(bad_path, vpp_campaign.campaigns_dir)
    assert any("fingerprint mismatch" in e for e in errs)


# ---------------------------------------------------------------------------
# QualityGate unit rules (no supervisor loop)
# ---------------------------------------------------------------------------


def _gate(**kw):
    defaults = dict(ordinary_turns=6, tail_turns=4, attempts_max=3)
    defaults.update(kw)
    return QualityGate(**defaults)


def test_gate_phase_tool_sets():
    gate = _gate()
    assert {DRAFT_TOOL, "conduct_research"} <= gate.allowed_tools(turn=1, attempts_remaining=3)
    assert "conduct_research" not in gate.allowed_tools(turn=7, attempts_remaining=3)
    assert "conduct_research" not in gate.allowed_tools(turn=1, attempts_remaining=0)
    gate.phase = PHASE_QUALITY_REVIEW
    assert gate.allowed_tools(turn=2, attempts_remaining=3) >= {REVIEW_TOOL}
    assert DRAFT_TOOL not in gate.allowed_tools(turn=2, attempts_remaining=3)
    gate.phase = PHASE_FINALIZE
    assert FINISH_TOOL in gate.allowed_tools(turn=2, attempts_remaining=3)
    assert DRAFT_TOOL not in gate.allowed_tools(turn=2, attempts_remaining=3)


def test_research_permitted_respects_ordinary_and_reserve():
    gate = _gate(ordinary_turns=6, tail_turns=4)  # total 10
    assert gate.research_permitted(turn=2, attempts_used=1) is True  # 3 + 3 <= 10
    assert gate.research_permitted(turn=6, attempts_used=1) is False  # next turn in tail
    assert gate.research_permitted(turn=3, attempts_used=3) is False  # no attempts left
    assert gate.research_permitted(turn=7, attempts_used=1) is False  # next turn in tail
    tight = _gate(ordinary_turns=6, tail_turns=2)  # total 8
    assert tight.research_permitted(turn=4, attempts_used=1) is True  # 5 + 3 == 8
    assert tight.research_permitted(turn=5, attempts_used=1) is False  # 6 + 3 > 8


def test_unresolved_never_authorizes_ready_and_honest_partial_may_finish():
    gate = _gate()
    payload = {"status": "ready", "seed": {}}
    gate.payload = payload
    gate.revision = 1
    gate.fingerprint = "x"
    review = dict(
        _review(1, "unresolved"),
        review_id="review_001",
        research_permitted=False,
        decision="unresolved",
    )
    gate.reviews.append(review)
    reason = gate.finish_block_reason({"candidate_id": CANDIDATE_ID, "revision": 1})
    assert reason and "never authorizes ready" in reason
    gate.payload = {"status": "incomplete_budget", "seed": {}}
    assert gate.finish_block_reason({"candidate_id": CANDIDATE_ID, "revision": 1}) is None
    assert honest_nonready({"status": "blocked"}) is True


def test_validate_review_requires_all_dimensions_and_research_gap():
    gate = _gate()
    gate.payload = {"status": "ready"}
    gate.revision = 1
    gate.fingerprint = "x"
    args = _review(1, "revise", research=True, gap="")
    errors, record = gate.validate_review(args, research_permitted=True)
    assert record is None and any("research_gap" in e for e in errors)
    args = _review(1, "revise")
    args["assessments"] = args["assessments"][:-1]
    errors, record = gate.validate_review(args, research_permitted=True)
    assert record is None and any("missing dimensions" in e for e in errors)
    errors, record = gate.validate_review(_review(1, "pass"), research_permitted=True)
    assert record is not None and errors == []


def test_ready_without_any_completed_investigation_is_not_finalized(tmp_path, vpp_campaign):
    """Rerun-7 gap: ready cannot finalize when no research investigation completed."""

    def failed_research(brief: str) -> dict:
        return {
            "run_id": "run-v5-1",
            "status": "failed",
            "brief": brief,
            "error": {"kind": "sandbox", "message": "research failed"},
            "sources_fetched": [],
            "usage": {},
        }

    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Investigate VPP."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
        conduct_research=failed_research,
    )
    finish = _tool_results(out, FINISH_TOOL)[0]
    assert finish["ok"] is False
    assert any(
        "requires at least one completed research investigation" in e for e in finish["errors"]
    )
    assert out["validated"] is False


# ---------------------------------------------------------------------------
# Strict offline verification: each tamper must be reported, never silently accepted.
# ---------------------------------------------------------------------------


def _approved_output(tmp_path, vpp_campaign):
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Establish VPP train/eval mechanism."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    assert out["validated"] is True
    return out


def _verify_tampered(tmp_path, vpp_campaign, out, name):
    path = tmp_path / name
    path.write_text(json.dumps(out, indent=2))
    return verify_campaign_output(path, vpp_campaign.campaigns_dir)


def test_offline_verify_detects_requirement_inventory_tamper(tmp_path, vpp_campaign):
    out = _approved_output(tmp_path, vpp_campaign)
    tampered = copy.deepcopy(out)
    inv = tampered["result"]["requirement_inventory"]
    target = next(row for row in inv if row["mandatory"])
    target["mandatory"] = False
    errors = _verify_tampered(tmp_path, vpp_campaign, tampered, "inv.json")
    assert errors, "inventory edit must not verify"
    assert any("inventory" in e for e in errors)


def test_offline_verify_detects_review_binding_revision_tamper(tmp_path, vpp_campaign):
    out = _approved_output(tmp_path, vpp_campaign)
    tampered = copy.deepcopy(out)
    tampered["result"]["quality_review_binding"]["revision"] = 2
    errors = _verify_tampered(tmp_path, vpp_campaign, tampered, "binding.json")
    assert errors, "review binding edit must not verify"


def test_offline_verify_detects_probe_quote_tamper(tmp_path, vpp_campaign):
    out = _approved_output(tmp_path, vpp_campaign)
    tampered = copy.deepcopy(out)
    tampered["result"]["local_probes"][0]["output_quote"] = "deterministic:  True"
    errors = _verify_tampered(tmp_path, vpp_campaign, tampered, "probe.json")
    assert errors, "probe quote edit must not verify"


def test_offline_verify_detects_source_bytes_tamper(tmp_path, vpp_campaign):
    out = _approved_output(tmp_path, vpp_campaign)
    run_dir = tmp_path / "runs" / "run-v5-1"
    source_file = next((run_dir / "sources").glob("*.txt"))
    source_file.write_text("Unrelated text that no longer contains the quoted passage.")
    errors = verify_campaign_output(
        _write(tmp_path, out, "source.json"), vpp_campaign.campaigns_dir
    )
    assert errors, "a changed stored source must not verify"


def _write(tmp_path, out, name):
    path = tmp_path / name
    path.write_text(json.dumps(out, indent=2))
    return path
