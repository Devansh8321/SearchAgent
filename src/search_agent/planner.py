"""V4/V5 condensed planner-brief intake and host-owned frozen requirement inventory."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import jsonschema

PLANNER_BRIEF_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "schemas" / "planner_brief.json"
)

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

DEFAULT_CATEGORY_POLICIES: dict[str, dict[str, Any]] = {
    "required_mechanism": {
        "mandatory": True,
        "allowed_bases": ["evidence", "local_probe", "design", "mixed"],
    },
    "hard_constraint": {
        "mandatory": True,
        "allowed_bases": ["evidence", "local_probe", "design", "supplied", "estimate", "mixed"],
    },
    "proposed_constraint": {
        "mandatory": False,
        "allowed_bases": [
            "evidence",
            "local_probe",
            "design",
            "estimate",
            "supplied",
            "mixed",
            "none",
        ],
    },
    "research_question": {
        "mandatory": False,
        "allowed_bases": [
            "evidence",
            "local_probe",
            "design",
            "estimate",
            "mixed",
            "none",
        ],
    },
    "requested_material": {
        "mandatory": False,
        "allowed_bases": [
            "evidence",
            "local_probe",
            "design",
            "supplied",
            "mixed",
            "none",
        ],
    },
}


def load_planner_brief_schema() -> dict[str, Any]:
    return json.loads(PLANNER_BRIEF_SCHEMA_PATH.read_text())


def validate_planner_brief(charter: Any) -> dict[str, Any]:
    """Validate and return a deep copy of the condensed planner brief.

    Preserves unfamiliar constraint keys. Raises ``jsonschema.ValidationError``
    or ``ValueError`` on invalid input.
    """
    if not isinstance(charter, dict):
        raise ValueError("planner brief must be a JSON object")
    schema = load_planner_brief_schema()
    jsonschema.validate(charter, schema)
    return copy.deepcopy(charter)


def canonical_charter_sha256(charter: dict[str, Any]) -> str:
    """Deterministic SHA-256 over canonical UTF-8 JSON of the frozen planner charter."""
    canonical = json.dumps(
        charter, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _format_constraint_text(key: str, value: Any) -> str:
    if isinstance(value, str):
        return f"{key}: {value}"
    return f"{key}: {json.dumps(value, ensure_ascii=False, sort_keys=True)}"


def _apply_policy_override(
    ref: str,
    category: str,
    overrides: dict[str, dict[str, Any]] | None,
) -> tuple[bool, list[str]]:
    base = DEFAULT_CATEGORY_POLICIES[category]
    mandatory = bool(base["mandatory"])
    allowed_bases = list(base["allowed_bases"])
    if not overrides:
        return mandatory, allowed_bases
    # Category-level override first, then exact requirement_ref override.
    for key in (category, ref):
        ov = overrides.get(key)
        if not isinstance(ov, dict):
            continue
        if "mandatory" in ov:
            mandatory = bool(ov["mandatory"])
        if "allowed_bases" in ov:
            raw_bases = ov["allowed_bases"]
            if not isinstance(raw_bases, list) or not raw_bases:
                raise ValueError(f"policy override for {key!r} has invalid allowed_bases")
            cleaned = [str(b) for b in raw_bases]
            invalid = [b for b in cleaned if b not in _VALID_BASES]
            if invalid:
                raise ValueError(
                    f"policy override for {key!r} contains unknown bases: {invalid}"
                )
            allowed_bases = cleaned
    return mandatory, allowed_bases


def build_requirement_inventory(
    charter: dict[str, Any],
    *,
    policy_overrides: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Derive the host-owned frozen requirement inventory from a V4 planner charter.

    Stable reference IDs preserve exact compatibility with V4 refs
    (``required_mechanisms[i]``, ``research_questions[i]``,
    ``requested_materials[i]``, ``constraints.<key>``) while attaching
    host-owned ``category``, ``original_text``, ``mandatory``, and
    ``allowed_bases`` policy metadata.
    """
    inventory: list[dict[str, Any]] = []

    for i, text in enumerate(charter.get("required_mechanisms") or []):
        ref = f"required_mechanisms[{i}]"
        mandatory, allowed_bases = _apply_policy_override(
            ref, "required_mechanism", policy_overrides
        )
        inventory.append(
            {
                "requirement_ref": ref,
                "category": "required_mechanism",
                "original_text": str(text),
                "mandatory": mandatory,
                "allowed_bases": allowed_bases,
            }
        )

    for i, text in enumerate(charter.get("research_questions") or []):
        ref = f"research_questions[{i}]"
        mandatory, allowed_bases = _apply_policy_override(
            ref, "research_question", policy_overrides
        )
        inventory.append(
            {
                "requirement_ref": ref,
                "category": "research_question",
                "original_text": str(text),
                "mandatory": mandatory,
                "allowed_bases": allowed_bases,
            }
        )

    for i, text in enumerate(charter.get("requested_materials") or []):
        ref = f"requested_materials[{i}]"
        mandatory, allowed_bases = _apply_policy_override(
            ref, "requested_material", policy_overrides
        )
        inventory.append(
            {
                "requirement_ref": ref,
                "category": "requested_material",
                "original_text": str(text),
                "mandatory": mandatory,
                "allowed_bases": allowed_bases,
            }
        )

    constraints = charter.get("constraints") or {}
    if isinstance(constraints, dict):
        for key, value in constraints.items():
            key_str = str(key)
            ref = f"constraints.{key_str}"
            cat = "proposed_constraint" if key_str.startswith("proposed_") else "hard_constraint"
            mandatory, allowed_bases = _apply_policy_override(ref, cat, policy_overrides)
            inventory.append(
                {
                    "requirement_ref": ref,
                    "category": cat,
                    "original_text": _format_constraint_text(key_str, value),
                    "mandatory": mandatory,
                    "allowed_bases": allowed_bases,
                }
            )

    return inventory
