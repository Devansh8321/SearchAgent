"""V5B+V5C tests: 18-field contract, frozen inventory, proportional readiness, repair."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_planner_brief import SAMPLE_CHARTER
from test_v5a_probes import CallableSupervisor

from search_agent.campaign import CampaignCatalog
from search_agent.finish import (
    load_finish_v5_schema,
    validate_finish_payload,
    verify_campaign_output,
)
from search_agent.planner import (
    build_requirement_inventory,
    canonical_charter_sha256,
    validate_planner_brief,
)
from search_agent.probes import ExecutionStore
from search_agent.sources import SourceStore
from search_agent.supervisor import (
    SUPERVISOR_SYSTEM_V5,
    _malformed_supervisor_tool_args,
    run_supervisor,
)

RISK_SCORER_CHARTER = json.loads(
    (Path(__file__).resolve().parents[1] / "eval" / "briefs" / "v5-risk-scorer.json").read_text()
)

_REVIEW_DIMS = (
    "causal_and_evidence",
    "source_independence",
    "solver_work",
    "public_solvability_leakage",
    "verification_constructibility",
    "readiness_and_research_efficiency",
)


def _review_args(revision: int, decision: str = "pass", **extra) -> dict:
    """A complete, adequate quality review for one candidate revision."""
    args = {
        "candidate_id": "candidate_001",
        "revision": revision,
        "decision": decision,
        "assessments": [
            {"dimension": d, "assessment": "adequate", "finding": f"{d} is supported."}
            for d in _REVIEW_DIMS
        ],
        "additional_research_needed": False,
        "summary": f"Revision {revision} reviewed.",
    }
    args.update(extra)
    return args


def _v5_coverage_rows(
    charter: dict,
    *,
    mandatory_status: str = "answered",
    mandatory_basis: str = "design",
    optional_status: str = "partial",
    evidence_indices: list[int] | None = None,
    probe_indices: list[int] | None = None,
) -> list[dict]:
    inv = build_requirement_inventory(charter)
    rows: list[dict] = []
    for item in inv:
        is_mand = bool(item["mandatory"])
        if is_mand:
            basis = "supplied" if item["category"] == "hard_constraint" else mandatory_basis
            rows.append(
                {
                    "requirement_ref": item["requirement_ref"],
                    "status": mandatory_status,
                    "basis": basis,
                    "assessment": f"Addressed {item['requirement_ref']} via {basis}.",
                    "evidence_indices": list(evidence_indices or [])
                    if basis == "evidence"
                    else [],
                    "probe_indices": list(probe_indices or [])
                    if basis == "local_probe"
                    else [],
                    "gaps": [] if mandatory_status == "answered" else ["Unresolved detail"],
                    "author_work": ["Implement concrete module."],
                }
            )
        else:
            rows.append(
                {
                    "requirement_ref": item["requirement_ref"],
                    "status": optional_status,
                    "basis": "estimate" if optional_status == "partial" else "design",
                    "assessment": f"Nonessential {item['requirement_ref']} scoped cleanly.",
                    "evidence_indices": [],
                    "probe_indices": [],
                    "gaps": (
                        ["Alternative benchmarks not exhaustively surveyed; nonblocking."]
                        if optional_status != "answered"
                        else []
                    ),
                    "author_work": ["Finalize fixture calibration."],
                }
            )
    return rows


def _v5_payload(
    charter: dict,
    *,
    status: str = "ready",
    material_kind: str = "synthetic",
    evidence: list[dict] | None = None,
    local_probes: list[dict] | None = None,
    materials: list[dict] | None = None,
    open_gaps: list[dict] | None = None,
    coverage: list[dict] | None = None,
) -> dict:
    ev = list(evidence or [])
    pr = list(local_probes or [])
    mats = (
        list(materials)
        if materials is not None
        else [
            {
                "material_id": "mat-harness",
                "description": "Proposed reduced Python harness and workload driver.",
                "origin": "author_generated",
                "visibility": "solver_visible",
                "intended_use": "Starting workspace with isolated defect to diagnose and repair.",
            },
            {
                "material_id": "mat-verifier-fixtures",
                "description": "Held-out reference trace and negative invariant suite.",
                "origin": "author_generated",
                "visibility": "verifier_only",
                "intended_use": "Independent acceptance verification outside solver reach.",
            },
        ]
    )
    gaps = (
        list(open_gaps)
        if open_gaps is not None
        else (
            []
            if status == "ready"
            else [
                {
                    "gap": "Missing empirical confirmation on target runtime.",
                    "blocking": True,
                    "reason": "Budget exhausted before running probe.",
                }
            ]
        )
    )
    return {
        "seed": {
            "domain": charter["domain"],
            "title": "Reconstruct Deterministic Risk Scorer Under Calibration Constraints",
            "problem": "Reconstruct a deterministic CPU risk scorer matching black-box behavior.",
            "draft_instruction": (
                "Scenario: You are maintaining a tabular risk service. Inside /work you are "
                "given the black-box oracle CLI and calibration fixtures. Produce /work/scorer.py "
                "satisfying monotonicity and calibration tolerances without modifying oracle files."
            ),
        },
        "task_blueprint": {
            "professional_goal": "Produce a deterministic CPU scorer matching oracle outputs.",
            "initial_state": (
                "Proposed initial workspace containing oracle binary/script, sample inputs, "
                "and baseline test harness."
            ),
            "difficulty_crux": (
                "Interacting piecewise monotonicity and tier-boundary calibration prevent simple "
                "linear fitting or memorization."
            ),
            "dependent_work": [
                "Probe oracle boundary behavior on structured inputs",
                "Fit and verify monotonic calibrated model",
            ],
            "deliverables": ["/work/scorer.py", "/work/calibration_report.json"],
            "acceptance_evidence": [
                "Verifier evaluates /work/scorer.py on held-out inputs with ECE <= 0.01",
                "Negative perturbation tests verify strict monotonicity across ordered factors",
                "Pristine oracle checksum verified before scoring",
            ],
            "material_kind": material_kind,
            "material_rationale": (
                "Charter specifies a synthetic/reduced strategy; author-generated fixtures "
                "preserve the essential technical mechanisms without external downloads."
            ),
            "private_answer_materials": [
                "Reference scorer implementation generating ground-truth held-out expectations",
                "Held-out evaluation dataset and monotonicity perturbation suite",
            ],
        },
        "materials": mats,
        "artifacts": [],
        "artifact_gap": (
            "No acquired external binary artifacts are required for this synthetic task."
        ),
        "evidence": ev,
        "local_probes": pr,
        "requirement_coverage": coverage if coverage is not None else _v5_coverage_rows(charter),
        "resource_proposal": {
            "cpu_cores": 2,
            "memory_mib": 2048,
            "basis": "estimate",
            "rationale": (
                "CPU-only lightweight Python numerical inference fits within 2 CPU / 2 GiB."
            ),
            "evidence_indices": [],
            "probe_indices": [],
            "gpu_required": False,
            "network_required": False,
        },
        "runtime_dependencies": {
            "apt": ["python3"],
            "pip": ["numpy==2.2.6", "pytest==8.4.2"],
            "rationale": "Standard CPU Python scientific stack; target installability unverified.",
        },
        "required_tools": ["python3", "pytest"],
        "pitfalls": [
            "Avoid letting solver read held-out oracle weights or fabricate calibration reports."
        ],
        "author_next_steps": [
            "Generate synthetic oracle and held-out test fixtures",
            "Implement independent verifier checking pristine checksums and negative cases",
        ],
        "limitations": [
            "Resource sizing is an unmeasured estimate until Author Agent runs benchmarks."
        ],
        "open_gaps": gaps,
        "status": status,
        "confidence": "medium",
        "rationale": (
            "All mandatory requirements and blueprint elements are grounded for authoring."
        ),
    }


def test_frozen_charter_sha256_and_inventory_policies():
    charter = validate_planner_brief(RISK_SCORER_CHARTER)
    reordered = {k: charter[k] for k in reversed(list(charter.keys()))}
    assert canonical_charter_sha256(charter) == canonical_charter_sha256(reordered)

    inv = build_requirement_inventory(charter)
    by_ref = {r["requirement_ref"]: r for r in inv}
    assert by_ref["required_mechanisms[0]"]["mandatory"] is True
    assert by_ref["constraints.gpu"]["mandatory"] is True
    assert by_ref["constraints.proposed_cpu_limit"]["mandatory"] is False
    assert by_ref["research_questions[0]"]["mandatory"] is False
    assert by_ref["requested_materials[0]"]["mandatory"] is False

    # Trusted host policy override can require empirical evidence/probe on a question.
    inv_strict = build_requirement_inventory(
        charter,
        policy_overrides={
            "research_questions[0]": {
                "mandatory": True,
                "allowed_bases": ["evidence", "local_probe"],
            }
        },
    )
    strict_q0 = next(r for r in inv_strict if r["requirement_ref"] == "research_questions[0]")
    assert strict_q0["mandatory"] is True
    assert strict_q0["allowed_bases"] == ["evidence", "local_probe"]


def test_v5_schema_has_18_required_top_level_fields_and_aggregates_errors():
    schema = load_finish_v5_schema()
    assert len(schema["required"]) == 18

    payload = _v5_payload(RISK_SCORER_CHARTER)
    del payload["seed"]["draft_instruction"]
    del payload["resource_proposal"]
    del payload["pitfalls"]
    errors = validate_finish_payload(
        payload, mode="planner", charter=RISK_SCORER_CHARTER, contract_version="v5"
    )
    assert any("seed.draft_instruction is missing" in e for e in errors)
    assert any("resource_proposal is missing" in e for e in errors)
    assert any("pitfalls is missing" in e for e in errors)


def test_proportional_readiness_allows_grounded_synthetic_without_downloads():
    # Synthetic task with zero downloads, artifacts=[], partial nonessential questions,
    # estimate resource proposal -> READY succeeds cleanly!
    payload = _v5_payload(RISK_SCORER_CHARTER, status="ready", material_kind="synthetic")
    errors = validate_finish_payload(
        payload, mode="planner", charter=RISK_SCORER_CHARTER, contract_version="v5"
    )
    assert errors == []


def test_proportional_readiness_rejects_mandatory_gaps_and_policy_violations():
    # 1. Mandatory mechanism partial -> blocks ready.
    payload_mand = _v5_payload(
        RISK_SCORER_CHARTER,
        status="ready",
        coverage=_v5_coverage_rows(RISK_SCORER_CHARTER, mandatory_status="partial"),
    )
    errs = validate_finish_payload(
        payload_mand, mode="planner", charter=RISK_SCORER_CHARTER, contract_version="v5"
    )
    assert any("mandatory requirement required_mechanisms[0] is partial" in e for e in errs)

    # 2. Blocking open_gap -> blocks ready.
    payload_gap = _v5_payload(
        RISK_SCORER_CHARTER,
        status="ready",
        open_gaps=[{"gap": "Missing oracle spec", "blocking": True, "reason": "Blocks build"}],
    )
    errs_gap = validate_finish_payload(
        payload_gap, mode="planner", charter=RISK_SCORER_CHARTER, contract_version="v5"
    )
    assert any("blocking open_gaps remain" in e for e in errs_gap)

    # 3. Empirical policy override forbids answering by design alone.
    overrides = {
        "required_mechanisms[0]": {
            "mandatory": True,
            "allowed_bases": ["evidence", "local_probe"],
        }
    }
    payload_design = _v5_payload(RISK_SCORER_CHARTER, status="ready")
    errs_policy = validate_finish_payload(
        payload_design,
        mode="planner",
        charter=RISK_SCORER_CHARTER,
        contract_version="v5",
        policy_overrides=overrides,
    )
    assert any("not permitted by its requirement policy" in e for e in errs_policy)

    # 4. Missing solver_visible material -> blocks ready.
    payload_vis = _v5_payload(
        RISK_SCORER_CHARTER,
        status="ready",
        materials=[
            {
                "material_id": "mat-private",
                "description": "Verifier only",
                "origin": "author_generated",
                "visibility": "verifier_only",
                "intended_use": "Verification only",
            }
        ],
    )
    errs_vis = validate_finish_payload(
        payload_vis, mode="planner", charter=RISK_SCORER_CHARTER, contract_version="v5"
    )
    assert any("visibility='solver_visible'" in e for e in errs_vis)

    # 5. acquired_existing material prior to V5D -> blocks ready; nonempty artifacts fails always.
    payload_acq = _v5_payload(
        RISK_SCORER_CHARTER,
        status="ready",
        material_kind="real_material",
        materials=[
            {
                "material_id": "mat-dataset",
                "description": "External binary dataset",
                "origin": "acquired_existing",
                "visibility": "solver_visible",
                "intended_use": "Solver input dataset",
            }
        ],
    )
    errs_acq = validate_finish_payload(
        payload_acq, mode="planner", charter=RISK_SCORER_CHARTER, contract_version="v5"
    )
    assert any("origin='acquired_existing'" in e for e in errs_acq)

    payload_art = _v5_payload(RISK_SCORER_CHARTER, status="incomplete_budget")
    payload_art["artifacts"] = [
        {"artifact_id": "art_000001", "material_id": "mat-harness", "description": "Fake"}
    ]
    errs_art = validate_finish_payload(
        payload_art, mode="planner", charter=RISK_SCORER_CHARTER, contract_version="v5"
    )
    assert any("artifacts must be empty prior to V5D" in e for e in errs_art)


def test_basis_link_integrity_and_valid_incomplete_preserved():
    payload = _v5_payload(RISK_SCORER_CHARTER, status="incomplete_budget")
    payload["requirement_coverage"][0]["basis"] = "local_probe"
    payload["requirement_coverage"][0]["probe_indices"] = []
    payload["resource_proposal"]["basis"] = "observed_probe"
    payload["resource_proposal"]["probe_indices"] = []
    errs = validate_finish_payload(
        payload, mode="planner", charter=RISK_SCORER_CHARTER, contract_version="v5"
    )
    assert any("basis='local_probe' but probe_indices is empty" in e for e in errs)
    assert any("resource_proposal uses basis='observed_probe'" in e for e in errs)

    # Valid incomplete_budget with unresolved mandatory items IS accepted (preserved).
    honest_incomplete = _v5_payload(
        RISK_SCORER_CHARTER,
        status="incomplete_budget",
        coverage=_v5_coverage_rows(RISK_SCORER_CHARTER, mandatory_status="partial"),
    )
    assert (
        validate_finish_payload(
            honest_incomplete,
            mode="planner",
            charter=RISK_SCORER_CHARTER,
            contract_version="v5",
        )
        == []
    )


def test_v5_supervisor_end_to_end_metadata_phase_repair_and_offline_verify(tmp_path: Path):
    campaigns_dir = tmp_path / "campaigns"
    run_dir = tmp_path / "runs" / "run-v5-1"
    sstore = SourceStore(run_dir / "sources")
    srec = sstore.add(
        "Virtual pipeline schedules keep separate train/eval state per model chunk "
        "across validation.",
        kind="web_fetch",
        requested_url="https://docs.example.org/vpp",
        final_url="https://docs.example.org/vpp",
    )
    estore = ExecutionStore(run_dir / "executions", run_id="run-v5-1")
    erec = estore.add(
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
                "contract_version": "5.0",
                "sandbox_env": {"image": "python:3.12-bookworm"},
            }
        )
    )
    cat = CampaignCatalog(campaigns_dir)
    cat.create_campaign("camp-v5")
    cat.sync_run_from_out_dir(run_dir)
    cat.attach_run("camp-v5", "run-v5-1")
    cat.close()

    def conduct(_brief: str):
        return {
            "run_id": "run-v5-1",
            "status": "completed",
            "brief": _brief,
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

    # Turn 1: conduct_research (exhausts max_research_runs=1).
    # Turn 2: finish_campaign with invalid probe quote -> gets post-budget repair guidance.
    # Turn 3: submit valid 18-field V5 ready payload citing source + probe!
    bad_payload = _v5_payload(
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
                "output_quote": "deterministic:  True",  # extra space -> rejected!
                "claim": "CPU determinism observed.",
                "limitations": ["Sandbox only."],
            }
        ],
    )
    good_payload = copy.deepcopy(bad_payload)
    good_payload["local_probes"][0]["output_quote"] = "deterministic: True"
    good_payload["requirement_coverage"][0]["basis"] = "evidence"
    good_payload["requirement_coverage"][0]["evidence_indices"] = [0]
    good_payload["resource_proposal"]["basis"] = "observed_probe"
    good_payload["resource_proposal"]["probe_indices"] = [0]

    sup = CallableSupervisor(
        [
            ("conduct_research", {"brief": "Investigate VPP lifecycle and CPU determinism."}),
            ("draft_campaign", bad_payload),
            ("submit_quality_review", _review_args(1)),
            ("finish_campaign", {"candidate_id": "candidate_001", "revision": 1}),
            ("draft_campaign", good_payload),
            ("submit_quality_review", _review_args(2)),
            ("finish_campaign", {"candidate_id": "candidate_001", "revision": 2}),
        ]
    )
    ckpt = tmp_path / "v5.checkpoint.json"
    out = run_supervisor(
        charter=SAMPLE_CHARTER,
        campaign_id="camp-v5",
        model="fake",
        client=sup,
        conduct_research=conduct,
        max_research_runs=1,
        max_supervisor_turns=6,
        checkpoint_path=ckpt,
        campaigns_dir=campaigns_dir,
        contract_version="v5",
    )

    # Verify V5 system prompt & opening inventory.
    assert out["transcript"][0]["content"] == SUPERVISOR_SYSTEM_V5
    opening = json.loads(out["transcript"][1]["content"])
    assert opening["charter_sha256"] == canonical_charter_sha256(SAMPLE_CHARTER)
    assert len(opening["requirement_inventory"]) == len(build_requirement_inventory(SAMPLE_CHARTER))

    # Full V5 gate: the first finalization fails on the probe quote, the host routes to
    # revision, and the repaired revision is reviewed before finishing.
    tool_msgs = [json.loads(m["content"]) for m in out["transcript"] if m["role"] == "tool"]
    failed_finish = tool_msgs[3]
    assert failed_finish["ok"] is False
    assert failed_finish["next_phase"] == "revision"
    assert any("output_quote" in e for e in failed_finish["errors"])
    assert out["result"]["quality_review_binding"]["revision"] == 2

    # Verify host trusted envelope on accepted V5 result.
    finished = out["result"]
    assert finished["contract_version"] == "5.0"
    assert finished["status"] == "ready"
    assert finished["charter_sha256"] == canonical_charter_sha256(SAMPLE_CHARTER)
    assert len(finished["verified_sources"]) == 1
    assert len(finished["verified_probes"]) == 1
    assert finished["target_environment"]["preflight_status"] == "not_performed"
    assert finished["research_environment"]["distinct_images"] == ["python:3.12-bookworm"]

    # Offline verification passes, and detects charter_sha256 tampering.
    saved = tmp_path / "v5-campaign.json"
    saved.write_text(json.dumps(out, indent=2))
    assert verify_campaign_output(saved, campaigns_dir) == []

    tampered = copy.deepcopy(out)
    tampered["result"]["charter_sha256"] = "0" * 64
    tampered_path = tmp_path / "v5-tampered.json"
    tampered_path.write_text(json.dumps(tampered, indent=2))
    tampered_errs = verify_campaign_output(tampered_path, campaigns_dir)
    assert any("charter_sha256 mismatch" in e for e in tampered_errs)

    # Checkpoint version guard refuses resuming a V5 checkpoint under V4.
    with pytest.raises(ValueError, match="contract_version"):
        run_supervisor(
            charter=SAMPLE_CHARTER,
            campaign_id="camp-v5",
            model="fake",
            client=CallableSupervisor([]),
            conduct_research=conduct,
            checkpoint_path=ckpt,
            campaigns_dir=campaigns_dir,
            contract_version="v4",
        )


def test_malformed_finish_args_lists_v5_fields():
    msg = _malformed_supervisor_tool_args("finish_campaign", mode="planner", contract_version="v5")
    assert msg["ok"] is False
    for key in ("task_blueprint", "local_probes", "resource_proposal", "runtime_dependencies"):
        assert key in msg["error"]


def test_v5_unvalidated_final_seed_reported_on_exhaustion(tmp_path: Path):
    """When return_unvalidated_on_exhaustion=True, preserve last failed seed + failed checks."""
    from search_agent.agent import ResearchError

    campaigns_dir = tmp_path / "campaigns"
    bad_payload = _v5_payload(SAMPLE_CHARTER, status="ready")
    bad_payload["open_gaps"] = [
        {"gap": "Unresolved blocker", "blocking": True, "reason": "Essential step missing"}
    ]

    def conduct(_brief: str) -> dict:
        return {"run_id": "run_unused", "status": "completed"}

    # Default (return_unvalidated_on_exhaustion=False) still raises ResearchError.
    gate_turns = [
        ("draft_campaign", bad_payload),
        ("submit_quality_review", _review_args(1, "revise")),
        ("draft_campaign", bad_payload),
    ]
    with pytest.raises(ResearchError, match="last validation errors"):
        run_supervisor(
            charter=SAMPLE_CHARTER,
            campaign_id="camp-strict",
            model="fake",
            client=CallableSupervisor(gate_turns),
            conduct_research=conduct,
            max_research_runs=1,
            max_supervisor_turns=1,
            review_tail_turns=2,
            campaigns_dir=campaigns_dir,
            contract_version="v5",
        )

    # Opt-in (return_unvalidated_on_exhaustion=True) preserves the seed and flags failed checks.
    out = run_supervisor(
        charter=SAMPLE_CHARTER,
        campaign_id="camp-unvalidated",
        model="fake",
        client=CallableSupervisor(gate_turns),
        conduct_research=conduct,
        max_research_runs=1,
        max_supervisor_turns=1,
        review_tail_turns=2,
        campaigns_dir=campaigns_dir,
        contract_version="v5",
        return_unvalidated_on_exhaustion=True,
    )
    assert out["validated"] is False
    assert out["output_contract_incomplete"] is True
    assert any("blocking" in e.lower() for e in out["failed_checks"])
    finished = out["result"]
    assert finished["validated"] is False
    assert finished["output_contract_incomplete"] is True
    assert finished["seed"]["title"] == bad_payload["seed"]["title"]
    assert "incomplete" in finished["validation_warning"].lower()

    saved = tmp_path / "unvalidated.json"
    saved.write_text(json.dumps(out, indent=2))
    verify_errs = verify_campaign_output(saved, campaigns_dir)
    assert verify_errs
    assert "unvalidated" in verify_errs[0].lower()
    assert any("blocking" in e.lower() for e in verify_errs)


class FinishReasonSupervisor:
    """Fake client: each step is (tool_name, args_or_raw_str, finish_reason).

    Steps beyond the scripted list repeat the last step, and every request's
    kwargs are recorded so tests can inspect them (for example ``max_tokens``).
    """

    def __init__(self, steps):
        self.steps = list(steps)
        self.requests: list[dict] = []
        self._i = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        NS = SimpleNamespace
        self.requests.append(dict(kwargs))
        step = self.steps[min(self._i, len(self.steps) - 1)]
        self._i += 1
        name, args, finish_reason = step
        raw = args if isinstance(args, str) else json.dumps(args)
        call = NS(id=f"fr_{self._i}", type="function", function=NS(name=name, arguments=raw))
        msg = NS(
            role="assistant",
            content=None,
            tool_calls=[call],
            model_dump=lambda **_kw: {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": name, "arguments": raw},
                    }
                ],
            },
        )
        return NS(
            choices=[NS(message=msg, finish_reason=finish_reason)],
            usage=NS(prompt_tokens=10, completion_tokens=5),
        )


def _tool_messages(transcript):
    return [json.loads(m["content"]) for m in transcript if m["role"] == "tool"]


def test_finish_problem_messages_name_required_fields_and_codes():
    from search_agent.supervisor import (
        EMPTY_FINISH_PAYLOAD,
        OUTPUT_TRUNCATED,
        _finish_payload_problem,
    )

    empty = _finish_payload_problem(EMPTY_FINISH_PAYLOAD, mode="planner", contract_version="v5")
    assert empty["ok"] is False
    assert empty["error_code"] == EMPTY_FINISH_PAYLOAD
    assert "task_blueprint" in empty["errors"][0]
    assert "requirement_coverage" in empty["errors"][0]

    cut = _finish_payload_problem(OUTPUT_TRUNCATED, mode="planner", contract_version="v5")
    assert cut["error_code"] == OUTPUT_TRUNCATED
    assert "token limit" in cut["errors"][0]


def test_truncated_and_empty_finish_calls_preserve_last_real_draft(tmp_path: Path):
    """Empty/truncated finish calls must not overwrite the real draft or its errors."""
    from search_agent.supervisor import OUTPUT_TRUNCATED

    campaigns_dir = tmp_path / "campaigns"
    bad_payload = _v5_payload(SAMPLE_CHARTER, status="ready")
    bad_payload["open_gaps"] = [
        {"gap": "Unresolved blocker", "blocking": True, "reason": "Essential step missing"}
    ]

    def conduct(_brief: str) -> dict:
        return {"run_id": "run_unused", "status": "completed"}

    # Turn 1: the real draft is stored (its semantic prechecks are kept as errors).
    # Turn 2: review requests revision, so drafting is available again.
    # Turns 3+: empty and truncated draft calls must not replace the real draft.
    steps = [
        ("draft_campaign", bad_payload, "tool_calls"),
        ("submit_quality_review", _review_args(1, "revise"), "tool_calls"),
        ("draft_campaign", {}, "tool_calls"),
        ("draft_campaign", '{"seed": {"title": "cut', "length"),
        ("draft_campaign", {}, "tool_calls"),
        ("draft_campaign", {}, "tool_calls"),
    ]
    client = FinishReasonSupervisor(steps)
    out = run_supervisor(
        charter=SAMPLE_CHARTER,
        campaign_id="camp-preserve",
        model="fake",
        client=client,
        conduct_research=conduct,
        max_research_runs=1,
        max_supervisor_turns=1,
        review_tail_turns=5,
        campaigns_dir=campaigns_dir,
        contract_version="v5",
        return_unvalidated_on_exhaustion=True,
    )
    assert out["validated"] is False
    # The saved draft is the real one, not {} from the empty calls.
    assert out["result"]["seed"]["title"] == bad_payload["seed"]["title"]
    # The real validation errors stay the reported checks.
    assert any("blocking" in e.lower() for e in out["failed_checks"])
    assert not any("token limit" in e for e in out["failed_checks"])
    # Truncated calls were reported with their distinct code.
    codes = [m.get("error_code") for m in _tool_messages(out["transcript"])]
    assert OUTPUT_TRUNCATED in codes
    assert "EMPTY_FINISH_PAYLOAD" in codes


def test_only_truncated_finish_calls_report_output_truncated(tmp_path: Path):
    """With no real draft, the fallback names the output-token truncation."""
    from search_agent.supervisor import OUTPUT_TRUNCATED

    def conduct(_brief: str) -> dict:
        return {"run_id": "run_unused", "status": "completed"}

    client = FinishReasonSupervisor(
        [("draft_campaign", '{"seed": {', "length")] * 10
    )
    out = run_supervisor(
        charter=SAMPLE_CHARTER,
        campaign_id="camp-truncated",
        model="fake",
        client=client,
        conduct_research=conduct,
        max_research_runs=1,
        max_supervisor_turns=1,
        review_tail_turns=2,
        campaigns_dir=tmp_path / "campaigns",
        contract_version="v5",
        return_unvalidated_on_exhaustion=True,
    )
    assert out["validated"] is False
    assert any("token limit" in e for e in out["failed_checks"])
    codes = [m.get("error_code") for m in _tool_messages(out["transcript"])]
    assert codes and set(codes) == {OUTPUT_TRUNCATED}
    # Ordinary allowance (1) plus the protected tail (2); no extra repair grants.
    assert out["usage"]["turns"] == 1 + 2


def test_research_budget_and_turns_are_separate_and_handoff_reports_turns(tmp_path: Path):
    """All three research runs execute while turns remain; handoff reports turns left."""
    from search_agent.supervisor import SUPERVISOR_MAX_OUTPUT_TOKENS

    conduct_calls: list[str] = []

    def conduct(brief: str) -> dict:
        conduct_calls.append(brief)
        return {"run_id": f"run-{len(conduct_calls)}", "status": "completed"}

    bad_payload = _v5_payload(SAMPLE_CHARTER, status="ready")
    steps = [
        ("conduct_research", {"brief": "first investigation"}, "tool_calls"),
        ("conduct_research", {"brief": "second investigation"}, "tool_calls"),
        ("conduct_research", {"brief": "third investigation"}, "tool_calls"),
        ("finish_campaign", bad_payload, "tool_calls"),
    ]
    client = FinishReasonSupervisor(steps)
    out = run_supervisor(
        charter=SAMPLE_CHARTER,
        campaign_id="camp-budget",
        model="fake",
        client=client,
        conduct_research=conduct,
        max_research_runs=3,
        max_supervisor_turns=10,
        campaigns_dir=tmp_path / "campaigns",
        contract_version="v5",
        return_unvalidated_on_exhaustion=True,
    )
    assert len(conduct_calls) == 3
    handoffs = [m for m in _tool_messages(out["transcript"]) if "runs_remaining" in m]
    assert handoffs[0]["supervisor_turns_remaining"] == 9
    assert handoffs[-1]["runs_remaining"] == 0
    assert all(req.get("max_tokens") == SUPERVISOR_MAX_OUTPUT_TOKENS for req in client.requests)


def test_v4_supervisor_requests_do_not_set_max_tokens(tmp_path: Path):
    from search_agent.agent import ResearchError

    client = FinishReasonSupervisor([("finish_campaign", {}, "tool_calls")])
    with pytest.raises(ResearchError):
        run_supervisor(
            "legacy objective",
            campaign_id="camp-v4-tokens",
            model="fake",
            client=client,
            conduct_research=lambda _b: {"run_id": "r", "status": "completed"},
            max_research_runs=1,
            max_supervisor_turns=1,
            force_finish_on_budget=False,
            contract_version="v4",
        )
    assert client.requests
    assert all("max_tokens" not in req for req in client.requests)



def test_v5_quotes_have_no_length_bounds_v4_keeps_them(tmp_path: Path):
    """V5 quote size is not host-enforced; V4 keeps its 16-1000 bounds unchanged."""
    import hashlib

    from search_agent.agent import EVIDENCE_SYSTEM_V5, check_evidence

    raw = "Alpha beta gamma. " + "filler " * 300 + "Tiny."
    sha = hashlib.sha256(raw.encode()).hexdigest()
    root = tmp_path / "sources"
    root.mkdir()
    (root / f"{sha}.txt").write_bytes(raw.encode())
    records = {
        "src_000001": {"source_id": "src_000001", "url": "https://example.test", "sha256": sha}
    }
    long_quote = ("filler " * 300).strip()
    assert len(long_quote) > 1000

    def item(quote: str) -> list[dict[str, str]]:
        return [{"claim": "c", "source_id": "src_000001", "quote": quote}]

    # V5: short and long verbatim quotes are accepted; non-verbatim still rejected.
    v5_verified, v5_errors, _, _ = check_evidence(
        item("Tiny.") + item(long_quote) + item("never in source text"),
        records,
        root,
        enforce_quote_length=False,
    )
    assert [e["code"] for e in v5_errors] == ["quote_not_verbatim"]
    assert len(v5_verified) == 2

    # V4 default: the same short and long quotes keep failing their bounds.
    _, v4_errors, _, _ = check_evidence(item("Tiny.") + item(long_quote), records, root)
    assert [e["code"] for e in v4_errors] == ["quote_too_short", "quote_too_long"]

    # The V5 prompt no longer advertises a quote length bound.
    assert "16-1000" not in EVIDENCE_SYSTEM_V5

def test_v5_quality_prompts_and_schema_compatibility():
    """Q1 refinements keep V4 prompts intact and add no new required V5 schema fields."""
    from search_agent.agent import EVIDENCE_SYSTEM, EVIDENCE_SYSTEM_V5, load_findings_schema
    from search_agent.finish import load_finish_v5_schema
    from search_agent.supervisor import SUPERVISOR_SYSTEM, SUPERVISOR_SYSTEM_V5

    assert EVIDENCE_SYSTEM != EVIDENCE_SYSTEM_V5
    assert SUPERVISOR_SYSTEM != SUPERVISOR_SYSTEM_V5
    assert "SOURCE HYGIENE AND REVISIONS" in EVIDENCE_SYSTEM_V5
    assert "SOURCE HYGIENE AND REVISIONS" not in EVIDENCE_SYSTEM
    assert "SOLVER's meaningful dependent operations" in SUPERVISOR_SYSTEM_V5
    assert "SOLVER's meaningful dependent operations" not in SUPERVISOR_SYSTEM

    finish_schema = load_finish_v5_schema()
    assert len(finish_schema["required"]) == 18
    findings_v5 = load_findings_schema(version="v5")
    assert set(findings_v5["required"]) == {"findings", "local_probes", "investigation_summary"}


def test_v5_quality_fixtures_parse_and_positive_validates():
    """Q2 rubric and fixed negative/positive fixtures exist and validate cleanly."""
    repo_root = Path(__file__).resolve().parents[1]
    assert (repo_root / "eval" / "R19_seed_quality_rubric.md").is_file()
    assert (repo_root / "eval" / "v5_seed_quality_rubric.md").is_file()

    fixtures = repo_root / "eval" / "fixtures" / "v5_quality"
    neg_seed = json.loads((fixtures / "rerun8_negative_seed.json").read_text(encoding="utf-8"))
    assert neg_seed["campaign_id"] == "v5-budget-rerun-8"
    assert (fixtures / "rerun8_expected_review.md").is_file()

    pos = json.loads((fixtures / "synthetic_positive_seed.json").read_text(encoding="utf-8"))
    assert (fixtures / "synthetic_expected_review.md").is_file()
    errors = validate_finish_payload(
        pos["payload"],
        mode="planner",
        charter=pos["charter"],
        contract_version="v5",
    )
    assert errors == []
