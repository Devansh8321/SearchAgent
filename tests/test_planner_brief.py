"""V5.1 slice A: exact upstream planner brief intake, frozen snapshot and inventory.

These tests run offline and use the byte-identical HQ inputs and references under
``eval/hq``. The reference snapshots are the HQ oracle: the frozen snapshot generated
here must equal them exactly.
"""

from __future__ import annotations

import copy
import json

import jsonschema
import pytest

from search_agent.planner import (
    PlannerBriefError,
    build_frozen_snapshot,
    build_requirement_inventory,
    canonical_brief_sha256,
    load_planner_brief_schema,
    parse_planner_brief_text,
    requirement_id,
    validate_planner_brief,
)
from tests.brief_fixtures import hq_dir, load_brief

HQ_NAMES = ("vpp-training", "risk-scorer")
TOP_LEVEL_KEYS = {
    "scope",
    "professional_goal",
    "uncovered_requirements",
    "research_questions",
    "evidence_requirements",
    "resource_proposal",
    "task_blueprint",
    "resource_estimate_status",
    "environment_contract",
    "skill_selection",
}


def _reference(name: str) -> dict:
    return json.loads((hq_dir(name) / "reference" / "requirements.snapshot.json").read_text())


@pytest.mark.parametrize("name", HQ_NAMES)
def test_hq_input_is_valid_and_has_exactly_the_ten_upstream_keys(name):
    brief = load_brief(name)
    assert set(brief) == TOP_LEVEL_KEYS
    jsonschema.validate(brief, load_planner_brief_schema())
    assert validate_planner_brief(brief) == brief


@pytest.mark.parametrize("name", HQ_NAMES)
def test_frozen_snapshot_equals_hq_reference_exactly(name):
    brief = load_brief(name)
    reference = _reference(name)
    assert build_frozen_snapshot(brief) == reference
    assert canonical_brief_sha256(brief) == reference["brief_sha256"]


def test_hq_row_counts_and_kinds_match_references():
    vpp = build_frozen_snapshot(load_brief("vpp-training"))["requirements"]
    risk = build_frozen_snapshot(load_brief("risk-scorer"))["requirements"]
    assert len(vpp) == 19
    assert len(risk) == 16


@pytest.mark.parametrize(
    ("name", "rows", "mandatory"),
    [("vpp-training", 19, 14), ("risk-scorer", 16, 12)],
)
def test_inventory_counts_and_mandatory_split(name, rows, mandatory):
    inventory = build_requirement_inventory(load_brief(name))
    assert len(inventory) == rows
    assert sum(1 for item in inventory if item["mandatory"]) == mandatory
    for item in inventory:
        assert item["original_value"] is not None
        assert item["category"] in {
            "design",
            "research_question",
            "evidence_requirement",
            "workflow",
        }


def test_inventory_protects_design_and_workflow_from_override():
    brief = load_brief("vpp-training")
    with pytest.raises(ValueError, match="cannot disable a protected obligation"):
        build_requirement_inventory(
            brief, policy_overrides={"design": {"mandatory": False}}
        )
    with pytest.raises(ValueError, match="cannot disable a protected obligation"):
        build_requirement_inventory(
            brief, policy_overrides={"workflow": {"mandatory": False}}
        )


def test_requirement_ids_repeat_across_briefs_so_refs_must_be_scoped():
    vpp = build_frozen_snapshot(load_brief("vpp-training"))
    risk = build_frozen_snapshot(load_brief("risk-scorer"))
    assert requirement_id("/scope") == vpp["requirements"][0]["id"]
    assert vpp["brief_sha256"] != risk["brief_sha256"]
    shared = {r["id"] for r in vpp["requirements"]} & {r["id"] for r in risk["requirements"]}
    assert shared, "fixture briefs are expected to share pointer-derived IDs"
    # (brief_sha256, id) is the unique key; the bare ID alone is not.
    assert {(vpp["brief_sha256"], i) for i in shared}.isdisjoint(
        {(risk["brief_sha256"], i) for i in shared}
    )


def test_canonical_hash_ignores_key_order_but_not_values():
    brief = load_brief("vpp-training")
    reordered = dict(reversed(list(brief.items())))
    assert canonical_brief_sha256(reordered) == canonical_brief_sha256(brief)
    mutated = copy.deepcopy(brief)
    mutated["scope"] = mutated["scope"] + " "
    assert canonical_brief_sha256(mutated) != canonical_brief_sha256(brief)


def test_extra_top_level_key_is_rejected():
    brief = load_brief("vpp-training")
    brief["summary_note"] = "not upstream"
    with pytest.raises(PlannerBriefError, match=r"summary_note|Additional properties"):
        validate_planner_brief(brief)


def test_missing_required_key_is_rejected():
    brief = load_brief("vpp-training")
    del brief["task_blueprint"]
    with pytest.raises(PlannerBriefError, match="task_blueprint"):
        validate_planner_brief(brief)


def test_condensed_v5_brief_gets_a_migration_error():
    condensed = {
        "domain": "ml_training",
        "task_family": "vpp_loss_divergence",
        "search_goal": "Find materials.",
        "required_mechanisms": ["x"],
        "research_questions": ["y"],
        "requested_materials": ["z"],
        "constraints": {},
    }
    with pytest.raises(PlannerBriefError, match="condensed"):
        validate_planner_brief(condensed)


def test_uncovered_requirements_are_rejected_at_intake():
    brief = load_brief("vpp-training")
    brief["uncovered_requirements"] = [{"note": "unsupported"}]
    with pytest.raises(PlannerBriefError, match="uncovered_requirements"):
        validate_planner_brief(brief)


def test_duplicate_keys_and_nonfinite_numbers_are_rejected_at_parse_time():
    text = json.dumps(load_brief("vpp-training"), ensure_ascii=False, separators=(",", ":"))
    duplicated = text[:-1] + ',"scope":"second"}'
    with pytest.raises(PlannerBriefError, match="duplicate JSON key"):
        parse_planner_brief_text(duplicated)
    with pytest.raises(PlannerBriefError, match="nonfinite JSON number"):
        parse_planner_brief_text(text.replace('"scope"', '"scope_x": NaN, "scope"', 1))


def test_large_selection_seed_round_trips_exactly():
    brief = load_brief("vpp-training")
    seed = brief["skill_selection"]["seed"]
    big = 2**60 + 7
    compact = json.dumps(brief, ensure_ascii=False, separators=(",", ":"))
    text = compact.replace(f'"seed":{seed}', f'"seed":{big}', 1)
    assert str(big) in text
    parsed = parse_planner_brief_text(text)
    assert parsed["skill_selection"]["seed"] == big
    assert canonical_brief_sha256(parsed) != canonical_brief_sha256(brief)
