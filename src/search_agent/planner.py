"""V5.1 upstream planner-brief intake, canonical identity, and host-owned requirement inventory.

The Search Agent consumes the exact upstream planner brief (see
``schemas/planner_brief.json``). Nothing here regenerates the brief. The host:

* parses the JSON once, rejecting duplicate keys and nonfinite numbers;
* rejects the retired condensed charter before any provider, sandbox or
  run-directory side effect;
* validates the observed contract semantics (selection counts, anchors, resource
  bounds, environment declarations);
* derives the canonical brief hash (the governing identity), the HQ-compatible
  requirement snapshot, and the policy-enriched requirement inventory used for
  coverage and finalization.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import jsonschema

PLANNER_BRIEF_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "schemas" / "planner_brief.json"
)

SNAPSHOT_SCHEMA_VERSION = 1

COVERAGE_BASES: tuple[str, ...] = (
    "evidence",
    "local_probe",
    "design",
    "estimate",
    "supplied",
    "mixed",
    "none",
)
_VALID_BASES = frozenset(COVERAGE_BASES)

MATERIAL_KINDS: tuple[str, ...] = ("real_material", "faithful_reduction", "synthetic", "hybrid")

# Requirement kinds mirror the HQ snapshot kinds. Category names are the host's
# inventory vocabulary. Policy is host-owned and versioned (not model-controlled).
KIND_CATEGORY = {
    "design": "design",
    "question": "research_question",
    "evidence": "evidence_requirement",
    "workflow": "workflow",
}

DEFAULT_CATEGORY_POLICIES: dict[str, dict[str, Any]] = {
    # Scope, professional goal and task blueprint: must be accounted for and answered.
    "design": {
        "mandatory": True,
        "allowed_bases": ["design", "evidence", "local_probe", "supplied", "mixed"],
    },
    # Research questions: investigate; partial only when justified and nonblocking.
    "research_question": {
        "mandatory": False,
        "allowed_bases": ["evidence", "local_probe", "design", "estimate", "mixed", "none"],
    },
    # Evidence requirements: obligations to address at the appropriate basis.
    "evidence_requirement": {
        "mandatory": True,
        "allowed_bases": ["evidence", "local_probe", "design", "estimate", "mixed"],
    },
    # Every selected skill workflow is mandatory.
    "workflow": {
        "mandatory": True,
        "allowed_bases": ["design", "evidence", "local_probe", "mixed"],
    },
}
# Obligations that no override may disable.
PROTECTED_CATEGORIES = frozenset({"design", "workflow"})

_CONDENSED_KEYS = frozenset(
    {
        "task_family",
        "search_goal",
        "required_mechanisms",
        "requested_materials",
        "constraints",
    }
)
_CONDENSED_MIGRATION_MESSAGE = (
    "condensed V4/V5 planner charter is retired (found keys: {found}). "
    "Supply the complete upstream planner brief with keys: scope, professional_goal, "
    "uncovered_requirements, research_questions, evidence_requirements, resource_proposal, "
    "task_blueprint, resource_estimate_status, environment_contract, skill_selection."
)


class PlannerBriefError(ValueError):
    """Invalid upstream planner brief. ``errors`` holds field-path diagnostics."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def load_planner_brief_schema() -> dict[str, Any]:
    return json.loads(PLANNER_BRIEF_SCHEMA_PATH.read_text(encoding="utf-8"))


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise PlannerBriefError([f"duplicate JSON key {key!r}"])
        out[key] = value
    return out


def _reject_nonfinite(token: str) -> Any:
    raise PlannerBriefError([f"nonfinite JSON number {token} is not allowed"])


def parse_planner_brief_text(text: str) -> dict[str, Any]:
    """Parse upstream brief JSON once: duplicate keys and NaN/Infinity are rejected.

    Python integers keep arbitrary precision, so large selection seeds round-trip exactly.
    """
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    except json.JSONDecodeError as exc:
        raise PlannerBriefError([f"invalid JSON: {exc.msg} at line {exc.lineno}"]) from exc
    return validate_planner_brief(value)


def canonical_brief_sha256(brief: dict[str, Any]) -> str:
    """Governing identity: SHA-256 of sorted-key, compact, UTF-8 JSON (no ASCII escaping)."""
    canonical = json.dumps(
        brief, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def requirement_id(source_pointer: str) -> str:
    """Observed HQ derivation: ``req-`` + first 12 hex digits of SHA-256(pointer).

    Pointers repeat across briefs, so IDs are only unique within one brief. Always scope
    references by brief hash plus ID.
    """
    return "req-" + hashlib.sha256(source_pointer.encode("utf-8")).hexdigest()[:12]


def _check_semantics(brief: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if brief.get("uncovered_requirements"):
        errors.append(
            "uncovered_requirements is nonempty; this upstream variant has no supported "
            "schema yet and is rejected at intake"
        )

    selection = brief["skill_selection"]
    contract = selection["synthesis_contract"]
    workflows = selection["workflow_requirements"]
    skills = selection["skills"]

    if selection["primary_subdomain"] != contract["family_id"]:
        errors.append(
            "skill_selection.primary_subdomain must equal synthesis_contract.family_id"
        )

    skill_ids = [s["id"] for s in skills]
    if len(set(skill_ids)) != len(skill_ids):
        errors.append("skill_selection.skills contains duplicate ids")
    workflow_ids = [w["id"] for w in workflows]
    if len(set(workflow_ids)) != len(workflow_ids):
        errors.append("skill_selection.workflow_requirements contains duplicate ids")
    for idx, skill in enumerate(skills):
        if skill["domain"] != selection["domain"]:
            errors.append(f"skill_selection.skills[{idx}].domain does not match selection domain")
        if skill["execution_mode"] not in selection["execution_modes"]:
            errors.append(
                f"skill_selection.skills[{idx}].execution_mode is not in execution_modes"
            )
    for idx, workflow in enumerate(workflows):
        if not workflow["skill_ids"]:
            errors.append(f"skill_selection.workflow_requirements[{idx}].skill_ids is empty")
        if len(set(workflow["skill_ids"])) != len(workflow["skill_ids"]):
            errors.append(
                f"skill_selection.workflow_requirements[{idx}].skill_ids contains duplicates"
            )

    anchors = contract["anchor_requirement_ids"]
    for anchor in anchors:
        if anchor not in workflow_ids:
            errors.append(f"anchor requirement {anchor!r} is not a selected workflow id")
    if len(set(anchors)) != len(anchors):
        errors.append("synthesis_contract.anchor_requirement_ids contains duplicates")

    coverage = contract["requirement_coverage"]
    selected = coverage["selected"]
    total = coverage["total"]
    if selected != len(workflows):
        errors.append(
            f"requirement_coverage.selected={selected} must equal the workflow count "
            f"{len(workflows)}"
        )
    if total < selected:
        errors.append("requirement_coverage.total must be >= selected")
    if total and selected / total + 1e-12 < coverage["target"]:
        errors.append("requirement_coverage selected/total is below target")

    env = brief["environment_contract"]
    if env["cpu_request"] > env["cpu_limit"]:
        errors.append("environment_contract.cpu_request must be <= cpu_limit")
    if env["memory_mib_request"] > env["memory_mib_limit"]:
        errors.append("environment_contract.memory_mib_request must be <= memory_mib_limit")
    if env["workspace_file_bytes"] > env["workspace_total_bytes"]:
        errors.append("environment_contract.workspace_file_bytes must be <= workspace_total_bytes")
    if env["gpu"] and "cpu" in str(contract["adaptation"]["execution_boundary"]).lower():
        errors.append("environment_contract.gpu=true conflicts with a CPU execution boundary")
    proposal = brief["resource_proposal"]
    if (
        proposal["cpu_limit"] > env["cpu_limit"]
        or proposal["memory_mib_limit"] > env["memory_mib_limit"]
    ):
        errors.append("resource_proposal exceeds environment_contract limits")

    material = brief["task_blueprint"]["material_kind"]
    if material not in MATERIAL_KINDS:
        errors.append(f"task_blueprint.material_kind {material!r} is not supported")

    for key in ("cpu_limit", "memory_mib_limit"):
        value = proposal[key]
        if isinstance(value, float) and not math.isfinite(value):
            errors.append(f"resource_proposal.{key} must be finite")
    return errors


def validate_planner_brief(brief: Any) -> dict[str, Any]:
    """Validate the exact upstream brief and return a deep copy.

    Raises ``PlannerBriefError`` with field-path diagnostics. Callers must run this before
    any provider call, sandbox startup or run-directory creation.
    """
    if not isinstance(brief, dict):
        raise PlannerBriefError(["planner brief must be a JSON object"])
    present_condensed = sorted(_CONDENSED_KEYS & set(brief))
    if present_condensed and "scope" not in brief:
        raise PlannerBriefError(
            [_CONDENSED_MIGRATION_MESSAGE.format(found=", ".join(present_condensed))]
        )
    schema = load_planner_brief_schema()
    validator = jsonschema.Draft202012Validator(schema)
    errors = []
    for err in sorted(validator.iter_errors(brief), key=lambda e: list(e.absolute_path)):
        path = ".".join(str(p) for p in err.absolute_path) or "<root>"
        errors.append(f"{path}: {err.message}")
        if len(errors) >= 20:
            break
    if errors:
        raise PlannerBriefError(errors)
    semantic = _check_semantics(brief)
    if semantic:
        raise PlannerBriefError(semantic)
    return copy.deepcopy(brief)


def build_requirement_rows(brief: dict[str, Any]) -> list[dict[str, Any]]:
    """HQ-compatible raw snapshot rows: ``id``, ``source_pointer``, ``kind``, ``value``.

    Order matches the observed HQ snapshots: design, research questions, evidence,
    then workflows. Values are exact upstream values, not paraphrases.
    """
    rows: list[dict[str, Any]] = []

    def add(pointer: str, kind: str, value: Any) -> None:
        rows.append(
            {
                "id": requirement_id(pointer),
                "source_pointer": pointer,
                "kind": kind,
                "value": copy.deepcopy(value),
            }
        )

    add("/scope", "design", brief["scope"])
    add("/professional_goal", "design", brief["professional_goal"])
    add("/task_blueprint", "design", brief["task_blueprint"])
    for i, text in enumerate(brief["research_questions"]):
        add(f"/research_questions/{i}", "question", text)
    for i, text in enumerate(brief["evidence_requirements"]):
        add(f"/evidence_requirements/{i}", "evidence", text)
    for i, workflow in enumerate(brief["skill_selection"]["workflow_requirements"]):
        add(f"/skill_selection/workflow_requirements/{i}", "workflow", workflow)
    return rows


def build_frozen_snapshot(brief: dict[str, Any]) -> dict[str, Any]:
    """Raw HQ-shaped snapshot: ``schema_version``, ``brief_sha256``, ``brief``, ``requirements``."""
    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "brief_sha256": canonical_brief_sha256(brief),
        "brief": copy.deepcopy(brief),
        "requirements": build_requirement_rows(brief),
    }


def _policy_for(
    ref: str,
    category: str,
    overrides: dict[str, dict[str, Any]] | None,
) -> tuple[bool, list[str]]:
    base = DEFAULT_CATEGORY_POLICIES[category]
    mandatory = bool(base["mandatory"])
    allowed_bases = list(base["allowed_bases"])
    if not overrides:
        return mandatory, allowed_bases
    for key in (category, ref):
        ov = overrides.get(key)
        if not isinstance(ov, dict):
            continue
        if "mandatory" in ov:
            if category in PROTECTED_CATEGORIES and not bool(ov["mandatory"]):
                raise ValueError(
                    f"policy override for {key!r} cannot disable a protected obligation"
                )
            mandatory = bool(ov["mandatory"])
        if "allowed_bases" in ov:
            raw_bases = ov["allowed_bases"]
            if not isinstance(raw_bases, list) or not raw_bases:
                raise ValueError(f"policy override for {key!r} has invalid allowed_bases")
            cleaned = [str(b) for b in raw_bases]
            invalid = [b for b in cleaned if b not in _VALID_BASES]
            if invalid:
                raise ValueError(f"policy override for {key!r} contains unknown bases: {invalid}")
            allowed_bases = cleaned
    return mandatory, allowed_bases


def build_requirement_inventory(
    brief: dict[str, Any],
    *,
    policy_overrides: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Host-owned policy-enriched inventory derived from the snapshot rows.

    Each row keeps the exact structured ``original_value`` and the host policy
    (``mandatory``, ``allowed_bases``). Candidates cannot change either field.
    """
    inventory: list[dict[str, Any]] = []
    for row in build_requirement_rows(brief):
        category = KIND_CATEGORY[row["kind"]]
        mandatory, allowed_bases = _policy_for(row["id"], category, policy_overrides)
        inventory.append(
            {
                "requirement_ref": row["id"],
                "source_pointer": row["source_pointer"],
                "category": category,
                "original_value": copy.deepcopy(row["value"]),
                "mandatory": mandatory,
                "allowed_bases": allowed_bases,
            }
        )
    return inventory
