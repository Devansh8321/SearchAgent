"""Deterministic tests for the revised V5.1 direction (resource semantics, fidelity naming,
research_role, same-brief history, research-image truthfulness, budgets, retired V4 surfaces).

No provider, Docker daemon or network access is used.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest

import search_agent.agent as agent_module
from search_agent import sandbox as sandbox_module
from search_agent.finish import load_finish_v5_schema, validate_finish_payload
from search_agent.quality_gate import REVIEW_DIMENSIONS
from search_agent.run_meta import CAMPAIGN_BUDGET_DEFAULTS, campaign_run_config
from search_agent.sandbox import Sandbox, target_image_problems
from search_agent.supervisor import SUPERVISOR_QUALITY_REVIEW, run_supervisor
from tests.brief_fixtures import hq_dir, load_brief
from tests.test_v5bc_contract import _v5_payload

VPP = load_brief("vpp-training")
RISK = load_brief("risk-scorer")
ROOT = Path(__file__).resolve().parents[1]


def _material(mid: str, role: str | None = None, origin: str = "author_generated", **extra):
    row = {
        "material_id": mid,
        "description": f"material {mid}",
        "origin": origin,
        "visibility": "solver_visible",
        "intended_use": "public fixture",
    }
    if role is not None:
        row["research_role"] = role
    row.update(extra)
    return row


# ---------------------------------------------------------------- resource semantics (8.2)


def test_resource_schema_uses_upstream_limit_names():
    props = load_finish_v5_schema()["properties"]["resource_proposal"]
    assert "cpu_limit" in props["required"] and "memory_mib_limit" in props["required"]
    assert "cpu_cores" not in props["properties"] and "memory_mib" not in props["properties"]
    assert props["properties"]["cpu_request"]["type"] == "number"
    assert props["properties"]["memory_mib_request"]["type"] == "integer"


def test_resource_proposal_within_ceiling_is_accepted():
    payload = _v5_payload(VPP)
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert not [e for e in errors if "resource_proposal" in e]


def test_resource_limit_above_frozen_ceiling_is_rejected():
    payload = _v5_payload(VPP)
    payload["resource_proposal"]["cpu_limit"] = 5  # frozen environment_contract.cpu_limit is 4
    payload["resource_proposal"]["memory_mib_limit"] = 8192  # ceiling is 4096
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert any("resource_proposal.cpu_limit 5 exceeds" in e for e in errors)
    assert any("resource_proposal.memory_mib_limit 8192 exceeds" in e for e in errors)


def test_reservation_above_its_limit_is_rejected_and_reservation_is_not_a_cap():
    payload = _v5_payload(VPP)
    payload["resource_proposal"].update(cpu_limit=2, cpu_request=3)
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert any("cpu_request must be <= cpu_limit" in e for e in errors)

    # A request below the limit is a reservation inside the ceiling, not an execution cap.
    payload["resource_proposal"].update(cpu_request=0.5, memory_mib_request=1024)
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert not [e for e in errors if "request" in e]


def test_disk_estimate_is_checked_against_declared_workspace_total():
    payload = _v5_payload(VPP)
    payload["resource_proposal"]["disk_mib"] = 3000  # workspace_total_bytes is 2 GiB
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert any("disk_mib 3000 exceeds" in e for e in errors)
    payload["resource_proposal"]["disk_mib"] = 1024
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert not [e for e in errors if "disk_mib" in e]


# ---------------------------------------------------------------- fidelity naming (7)


def test_fidelity_dimension_uses_the_doc_name_everywhere():
    assert "charter_and_workflow_fidelity" in REVIEW_DIMENSIONS
    assert "brief_and_workflow_fidelity" not in REVIEW_DIMENSIONS
    assert len(REVIEW_DIMENSIONS) == 7
    assert "CHARTER AND WORKFLOW FIDELITY" in SUPERVISOR_QUALITY_REVIEW
    assert "charter_and_workflow_fidelity" in SUPERVISOR_QUALITY_REVIEW


# ---------------------------------------------------------------- research_role (9.3)


def test_primary_material_without_linked_evidence_or_probe_is_rejected():
    payload = _v5_payload(VPP, materials=[_material("mat-case", role="primary")])
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert any("materials[0] (mat-case) is research_role='primary' but links no evidence" in e
               for e in errors)


def test_primary_material_with_links_passes_the_role_rule():
    payload = _v5_payload(
        VPP,
        materials=[_material("mat-case", role="primary", evidence_indices=[0])],
    )
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert not [e for e in errors if "research_role='primary'" in e]


def test_constructed_role_cannot_claim_an_acquired_artifact():
    payload = _v5_payload(
        VPP,
        materials=[_material("mat-x", role="constructed", origin="acquired_existing")],
    )
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert any("research_role='constructed' but origin='acquired_existing'" in e for e in errors)


def test_research_role_enum_is_closed():
    props = load_finish_v5_schema()["properties"]["materials"]["items"]["properties"]
    assert props["research_role"]["enum"] == ["primary", "background", "constructed"]
    required = load_finish_v5_schema()["properties"]["materials"]["items"]["required"]
    assert "research_role" not in required


# ---------------------------------------------------------------- research image (8.1)


def test_target_image_problems_cover_each_fail_fast_condition(monkeypatch):
    target = "registry.example/terminus2-full:latest"
    monkeypatch.setattr(sandbox_module, "inspect_image_id", lambda image: "sha256:present")
    assert target_image_problems(
        sandbox_enabled=True, sandbox_image=target, target_image=target
    ) == []

    no_sandbox = target_image_problems(
        sandbox_enabled=False, sandbox_image=target, target_image=target
    )
    assert any("needs --sandbox" in p for p in no_sandbox)

    other = target_image_problems(
        sandbox_enabled=True, sandbox_image="python:3.12-bookworm", target_image=target
    )
    assert any("not the brief's environment_contract.base_image" in p for p in other)
    assert len(other) == 1  # mismatch is reported without also probing a substitute

    monkeypatch.setattr(sandbox_module, "inspect_image_id", lambda image: "")
    absent = target_image_problems(
        sandbox_enabled=True, sandbox_image=target, target_image=target
    )
    assert any("not present locally" in p for p in absent)


def test_matches_target_requires_exact_reference_and_resolved_image_id(tmp_path):
    sb = Sandbox(tmp_path / "ws", image="registry.example/terminus2-full:latest")
    sb.env_info["image_id"] = "sha256:abc"
    sb.annotate_target("registry.example/terminus2-full:latest")
    assert sb.env_info["matches_target"] is True
    assert sb.env_info["target_limits_applied"] is False
    assert sb.env_info["limit_policy"] == "deployment_cap"

    sb.annotate_target("registry.example/other:latest")
    assert sb.env_info["matches_target"] is False

    sb.env_info["image_id"] = ""
    sb.annotate_target("registry.example/terminus2-full:latest")
    assert sb.env_info["matches_target"] is False


def test_probe_tools_without_a_container_reports_none_and_drops_unsafe_names(tmp_path):
    sb = Sandbox(tmp_path / "ws")
    observed = sb.probe_tools(["python3", "gcc", "bad name; rm -rf /"])
    assert observed == {"python3": None, "gcc": None}
    assert sb.env_info["observed_tools"] == observed


# ---------------------------------------------------------------- budgets and CLI (3, 12)


def test_budget_defaults_are_canonical_and_recorded():
    assert CAMPAIGN_BUDGET_DEFAULTS == {
        "max_research_runs": 3,
        "max_supervisor_turns": 24,
        "review_tail_turns": 8,
        "research_turns": 30,
        "max_searches": 10,
        "max_reads": 15,
    }
    sig = inspect.signature(run_supervisor).parameters
    assert sig["max_research_runs"].default == 3
    assert sig["review_tail_turns"].default == 8
    config = campaign_run_config(sandbox_enabled=False, research_turns=30)
    assert config["max_research_runs"] == 3 and config["sandbox_enabled"] is False
    with pytest.raises(ValueError, match="unknown campaign config keys"):
        campaign_run_config(max_run=3)


def _cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    return subprocess.run(
        [sys.executable, "-m", "search_agent", *args],
        capture_output=True, text=True, env=env, cwd=ROOT, check=False,
    )


def test_campaign_help_shows_default_research_runs_of_three():
    done = _cli("campaign", "--help")
    assert done.returncode == 0
    assert "research runs (default 3)" in done.stdout
    assert "--require-target-image" in done.stdout


def test_require_target_image_fails_before_any_provider_call_or_output(tmp_path):
    out = tmp_path / "out"
    done = _cli(
        "campaign",
        "--planner-brief", str(hq_dir("vpp-training") / "input" / "planner-brief.json"),
        "--campaign-id", "req-target",
        "--out", str(out),
        "--model", "fake-model",
        "--require-target-image",
    )
    assert done.returncode == 2
    assert "needs --sandbox" in done.stderr
    assert not out.exists()


# ---------------------------------------------------------------- retired V4 surfaces (11)


def test_retired_seed_generation_and_v4_citation_surfaces_are_gone():
    import search_agent.finish as finish_module

    assert not hasattr(agent_module, "SEED_SYSTEM")
    assert not hasattr(agent_module, "load_seed_schema")
    assert not hasattr(finish_module, "verify_cross_run_citations")
    assert not (ROOT / "schemas" / "seed.json").exists()
    with pytest.raises(ValueError, match="task_seed"):
        agent_module.research(
            "task", out_dir=Path("/tmp/unused"), model="fake", client=None, purpose="task_seed"
        )
