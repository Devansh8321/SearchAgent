"""V4 provisional finish schema and host-side acceptance checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jsonschema

from .agent import check_evidence
from .campaign import CampaignCatalog
from .planner import build_requirement_inventory, canonical_charter_sha256
from .probes import ExecutionResolver, validate_local_probes
from .run_meta import is_v5_contract, normalize_contract_version
from .sources import SourceError, read_source

FINISH_V5_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "finish_v5.json"


def load_finish_v5_schema() -> dict[str, Any]:
    """Load the consolidated 18-field V5 finish JSON Schema."""
    return json.loads(FINISH_V5_SCHEMA_PATH.read_text(encoding="utf-8"))

COVERAGE_STATUSES = ("supported", "partial", "unsupported", "not_established")
MATERIAL_ROLES = ("primary", "supporting")

FINISH_SCHEMA_LEGACY: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["seed", "evidence", "status", "confidence", "open_gaps", "rationale"],
    "properties": {
        "seed": {
            "type": "object",
            "additionalProperties": False,
            "required": ["domain", "problem"],
            "properties": {
                "domain": {"type": "string"},
                "problem": {"type": "string"},
            },
        },
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["claim", "run_id", "source_id", "quote"],
                "properties": {
                    "claim": {"type": "string"},
                    "run_id": {"type": "string"},
                    "source_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
            },
        },
        "status": {
            "type": "string",
            "enum": ["ready", "incomplete_budget", "blocked"],
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "open_gaps": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
}

_REQUIREMENT_COVERAGE_ITEM = {
    "type": "object",
    "additionalProperties": False,
    "required": ["requirement_ref", "status", "assessment", "evidence_indices"],
    "properties": {
        "requirement_ref": {"type": "string"},
        "status": {"type": "string", "enum": list(COVERAGE_STATUSES)},
        "assessment": {"type": "string"},
        "evidence_indices": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
        },
    },
}

_MATERIAL_ITEM = {
    "type": "object",
    "additionalProperties": False,
    "required": ["role", "description", "run_id", "source_id"],
    "properties": {
        "role": {"type": "string", "enum": list(MATERIAL_ROLES)},
        "description": {"type": "string"},
        "run_id": {"type": "string"},
        "source_id": {"type": "string"},
    },
}

_CONSTRUCTION_DIRECTION = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "professional_goal",
        "initial_state",
        "difficulty_crux",
        "intended_work",
        "completion_evidence",
        "feasibility",
    ],
    "properties": {
        "professional_goal": {"type": "string"},
        "initial_state": {"type": "string"},
        "difficulty_crux": {"type": "string"},
        "intended_work": {"type": "array", "items": {"type": "string"}},
        "completion_evidence": {"type": "array", "items": {"type": "string"}},
        "feasibility": {"type": "string"},
    },
}

FINISH_SCHEMA_V4: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "seed",
        "evidence",
        "requirement_coverage",
        "materials",
        "construction_direction",
        "status",
        "confidence",
        "open_gaps",
        "rationale",
    ],
    "properties": {
        **FINISH_SCHEMA_LEGACY["properties"],
        "requirement_coverage": {
            "type": "array",
            "items": _REQUIREMENT_COVERAGE_ITEM,
        },
        "materials": {"type": "array", "items": _MATERIAL_ITEM},
        "construction_direction": _CONSTRUCTION_DIRECTION,
    },
}


_LOCAL_PROBE_ITEM: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["run_id", "execution_id", "output_quote", "claim", "limitations"],
    "properties": {
        "run_id": {"type": "string", "minLength": 1},
        "execution_id": {"type": "string", "minLength": 1},
        "output_quote": {"type": "string", "minLength": 1},
        "claim": {"type": "string", "minLength": 1},
        "limitations": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "minLength": 1},
        },
    },
}

FINISH_SCHEMA_V5A: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        *FINISH_SCHEMA_V4["required"],
        "local_probes",
    ],
    "properties": {
        **FINISH_SCHEMA_V4["properties"],
        "local_probes": {"type": "array", "items": _LOCAL_PROBE_ITEM},
    },
}

FINISH_SCHEMA_V5A_LEGACY: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        *FINISH_SCHEMA_LEGACY["required"],
        "local_probes",
    ],
    "properties": {
        **FINISH_SCHEMA_LEGACY["properties"],
        "local_probes": {"type": "array", "items": _LOCAL_PROBE_ITEM},
    },
}


def finish_schema_for_mode(mode: str, *, contract_version: str = "v4") -> dict[str, Any]:
    norm = normalize_contract_version(contract_version)
    if norm == "v5":
        return load_finish_v5_schema()
    if norm == "v5a":
        return FINISH_SCHEMA_V5A if mode == "planner" else FINISH_SCHEMA_V5A_LEGACY
    return FINISH_SCHEMA_V4 if mode == "planner" else FINISH_SCHEMA_LEGACY


QUALITY_REVIEW_MARKER = "v5-quality-review-1"


def verify_quality_review_binding(binding: Any, payload: dict[str, Any]) -> list[str]:
    """Check host quality-review metadata against the saved seed payload.

    The binding is host-attached metadata, not a model-submitted field. It proves
    the exact seed that was finalized is the one that was reviewed and approved.
    """
    if not isinstance(binding, dict):
        return ["quality_review_binding must be an object"]
    if binding.get("marker") != QUALITY_REVIEW_MARKER:
        return [f"quality_review_binding marker {binding.get('marker')!r} is not recognized"]
    errors: list[str] = []
    recorded = str(binding.get("fingerprint") or "")
    actual = canonical_payload_sha256(payload)
    if recorded != actual:
        errors.append(
            "quality review binding fingerprint mismatch: the seed changed after its "
            f"review (recorded {recorded[:12]} != actual {actual[:12]})"
        )
    decision = binding.get("decision")
    if decision not in ("pass", "unresolved"):
        errors.append(f"quality review decision {decision!r} does not authorize finalization")
    if decision == "unresolved" and payload.get("status") not in (
        "incomplete_budget",
        "blocked",
    ):
        errors.append("an unresolved review cannot authorize a ready seed")
    if not binding.get("review_id"):
        errors.append("quality_review_binding is missing review_id")
    return errors


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    """Stable digest of a model-submitted finish payload (sorted keys, compact JSON)."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def expected_requirement_refs(charter: dict[str, Any]) -> list[str]:
    refs: list[str] = []
    for i, _ in enumerate(charter.get("required_mechanisms") or []):
        refs.append(f"required_mechanisms[{i}]")
    for i, _ in enumerate(charter.get("research_questions") or []):
        refs.append(f"research_questions[{i}]")
    for i, _ in enumerate(charter.get("requested_materials") or []):
        refs.append(f"requested_materials[{i}]")
    constraints = charter.get("constraints") or {}
    if isinstance(constraints, dict):
        for key in constraints:
            refs.append(f"constraints.{key}")
    return refs


def mandatory_requirement_refs(charter: dict[str, Any]) -> set[str]:
    refs = {
        f"required_mechanisms[{i}]"
        for i, _ in enumerate(charter.get("required_mechanisms") or [])
    }
    constraints = charter.get("constraints") or {}
    if isinstance(constraints, dict):
        for key in constraints:
            if str(key).startswith("proposed_"):
                continue
            refs.add(f"constraints.{key}")
    return refs


MAX_VALIDATION_ERRORS = 12


def _format_path(path: Any) -> str:
    parts: list[str] = []
    for elem in path:
        if isinstance(elem, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{elem}]"
            else:
                parts.append(f"[{elem}]")
        else:
            parts.append(str(elem))
    return ".".join(parts)


def _format_schema_error(exc: jsonschema.ValidationError) -> str:
    path = _format_path(exc.absolute_path)
    if exc.validator == "required" and isinstance(exc.message, str):
        # jsonschema message: "'feasibility' is a required property"
        missing = exc.message.split("'", 2)
        if len(missing) >= 2:
            field = f"{path}.{missing[1]}" if path else missing[1]
            return f"{field} is missing. This field is required."
    return f"{path}: {exc.message}" if path else exc.message


def _check_index_bounds(
    indices: list[Any],
    *,
    array_len: int,
    owner: str,
    target_name: str,
    errors: list[str],
) -> None:
    for idx in indices:
        if not isinstance(idx, int) or idx < 0 or idx >= array_len:
            if array_len == 0:
                errors.append(
                    f"{owner} references {target_name}[{idx}], "
                    f"but the {target_name} array is empty."
                )
            else:
                errors.append(
                    f"{owner} references {target_name}[{idx}], but the {target_name} array has "
                    f"{array_len} entries (valid indices: 0-{array_len - 1})."
                )


def _validate_v5_finish_semantics(
    args: dict[str, Any],
    *,
    charter: dict[str, Any] | None,
    requirement_inventory: list[dict[str, Any]] | None,
    policy_overrides: dict[str, dict[str, Any]] | None,
    artifacts_enabled: bool,
) -> list[str]:
    """V5B+V5C structural/provenance checks separated from proportional readiness gates."""
    errors: list[str] = []
    evidence = args.get("evidence") or []
    local_probes = args.get("local_probes") or []
    coverage = args.get("requirement_coverage") or []
    materials = args.get("materials") or []
    artifacts = args.get("artifacts") or []
    open_gaps = args.get("open_gaps") or []
    limitations = args.get("limitations") or []
    resource_proposal = args.get("resource_proposal") or {}
    blueprint = args.get("task_blueprint") or {}
    status = str(args.get("status") or "")

    inventory = (
        list(requirement_inventory)
        if requirement_inventory is not None
        else (
            build_requirement_inventory(charter, policy_overrides=policy_overrides)
            if charter is not None
            else []
        )
    )
    inv_by_ref = {str(item["requirement_ref"]): item for item in inventory}
    expected_refs = [str(item["requirement_ref"]) for item in inventory]

    # 1. Requirement inventory coverage & basis-link integrity (always enforced).
    seen_refs: set[str] = set()
    unknown_refs: list[str] = []
    coverage_by_ref: dict[str, dict[str, Any]] = {}
    for row in coverage:
        ref = str(row.get("requirement_ref") or "")
        if ref in seen_refs:
            errors.append(
                f"requirement_coverage contains {ref!r} twice. Include it only once."
            )
        seen_refs.add(ref)
        coverage_by_ref[ref] = row
        if inventory and ref not in inv_by_ref:
            unknown_refs.append(ref)

        ev_indices = row.get("evidence_indices") or []
        pr_indices = row.get("probe_indices") or []
        _check_index_bounds(
            ev_indices,
            array_len=len(evidence),
            owner=ref,
            target_name="evidence",
            errors=errors,
        )
        _check_index_bounds(
            pr_indices,
            array_len=len(local_probes),
            owner=ref,
            target_name="local_probes",
            errors=errors,
        )

        row_status = str(row.get("status") or "")
        basis = str(row.get("basis") or "")
        assessment = str(row.get("assessment") or "").strip()
        if basis == "evidence" and not ev_indices:
            errors.append(
                f"{ref} uses basis='evidence' but evidence_indices is empty. "
                "Cite supporting evidence or select the actual basis."
            )
        elif basis == "local_probe" and not pr_indices:
            errors.append(
                f"{ref} uses basis='local_probe' but probe_indices is empty. "
                "Cite a verified local probe or select the actual basis."
            )
        elif basis == "mixed" and not ev_indices and not pr_indices and len(assessment) < 20:
            errors.append(
                f"{ref} uses basis='mixed' without linked evidence/probes or a concrete "
                "multi-basis assessment."
            )
        elif basis == "none" and row_status == "answered":
            errors.append(
                f"{ref} cannot have status='answered' with basis='none'. "
                "Provide a real basis or mark the requirement partial/not_established."
            )

        if ref in inv_by_ref and row_status == "answered":
            allowed = inv_by_ref[ref].get("allowed_bases") or []
            if allowed and basis not in allowed:
                errors.append(
                    f"{ref} uses basis={basis!r} for status='answered', which is not "
                    f"permitted by its requirement policy (allowed: {', '.join(allowed)})."
                )

    if unknown_refs:
        valid_list = ", ".join(expected_refs)
        for ref in unknown_refs:
            errors.append(
                f"Unknown requirement_ref {ref!r}. Valid references: {valid_list}."
            )
    if expected_refs:
        missing_refs = [ref for ref in expected_refs if ref not in seen_refs]
        if missing_refs:
            errors.append(
                "Missing requirement_coverage entries: " + ", ".join(missing_refs) + "."
            )

    # 2. Index links on materials, resource_proposal, and open_gaps.
    seen_material_ids: set[str] = set()
    for i, mat in enumerate(materials):
        mid = str(mat.get("material_id") or "")
        if mid in seen_material_ids:
            errors.append(
                f"materials[{i}].material_id {mid!r} is duplicated. Material IDs must be unique."
            )
        seen_material_ids.add(mid)
        _check_index_bounds(
            mat.get("evidence_indices") or [],
            array_len=len(evidence),
            owner=f"materials[{i}] ({mid})",
            target_name="evidence",
            errors=errors,
        )
        _check_index_bounds(
            mat.get("probe_indices") or [],
            array_len=len(local_probes),
            owner=f"materials[{i}] ({mid})",
            target_name="local_probes",
            errors=errors,
        )

    _check_index_bounds(
        resource_proposal.get("evidence_indices") or [],
        array_len=len(evidence),
        owner="resource_proposal",
        target_name="evidence",
        errors=errors,
    )
    _check_index_bounds(
        resource_proposal.get("probe_indices") or [],
        array_len=len(local_probes),
        owner="resource_proposal",
        target_name="local_probes",
        errors=errors,
    )
    if resource_proposal.get("basis") == "observed_probe" and not (
        resource_proposal.get("probe_indices") or []
    ):
        errors.append(
            "resource_proposal uses basis='observed_probe' but probe_indices is empty. "
            "Link the supporting local probe or use basis='estimate' / 'charter_constraint'."
        )

    for i, gap in enumerate(open_gaps):
        for ref in gap.get("requirement_refs") or []:
            if inventory and ref not in inv_by_ref:
                errors.append(
                    f"open_gaps[{i}].requirement_refs contains unknown ref {ref!r}."
                )

    # 3. Artifact rules (fail closed prior to V5D; check material_id linkage).
    if artifacts and not artifacts_enabled:
        errors.append(
            "artifacts must be empty prior to V5D (transferable binary artifact registration "
            "is not yet enabled). Explain missing or unneeded acquisitions in artifact_gap."
        )
    for i, art in enumerate(artifacts):
        mid = str(art.get("material_id") or "")
        if mid not in seen_material_ids:
            errors.append(
                f"artifacts[{i}].material_id {mid!r} does not match any entry in materials."
            )

    # 4. Honest incomplete/blocked status requires concrete open_gaps.
    if status in {"incomplete_budget", "blocked"} and not open_gaps:
        errors.append(
            f"status={status!r} requires at least one entry in open_gaps explaining the "
            "unresolved prerequisite or blocker."
        )

    # 5. Proportional readiness gates (status == 'ready' ONLY).
    if status == "ready":
        blocking_gaps = [g for g in open_gaps if g.get("blocking") is True]
        if blocking_gaps:
            names = "; ".join(str(g.get("gap") or "")[:80] for g in blocking_gaps[:3])
            errors.append(
                f"Cannot report ready while blocking open_gaps remain: {names}. "
                "Resolve them or submit status='incomplete_budget' / 'blocked'."
            )

        for item in inventory:
            ref = str(item["requirement_ref"])
            row = coverage_by_ref.get(ref)
            if item.get("mandatory"):
                if row is None or row.get("status") != "answered":
                    actual = "missing" if row is None else str(row.get("status"))
                    errors.append(
                        f"Cannot report ready: mandatory requirement {ref} is {actual}. "
                        "Resolve it or choose status='incomplete_budget' / 'blocked'."
                    )
            elif (
                row is not None
                and row.get("status") != "answered"
                and not (row.get("gaps") or [])
                and not limitations
            ):
                errors.append(
                    f"Non-mandatory requirement {ref} is {row.get('status')!r} under "
                    "status='ready' without recording the limitation in row.gaps or "
                    "top-level limitations."
                )

        if not materials or not any(m.get("visibility") == "solver_visible" for m in materials):
            errors.append(
                "Cannot report ready: materials must include at least one entry with "
                "visibility='solver_visible'."
            )
        if not (blueprint.get("deliverables") or []):
            errors.append(
                "Cannot report ready: task_blueprint.deliverables must be nonempty."
            )
        if not (blueprint.get("acceptance_evidence") or []):
            errors.append(
                "Cannot report ready: task_blueprint.acceptance_evidence must be nonempty."
            )

        # Material-strategy-aware gate (no unconditional download requirement for
        # faithful_reduction or synthetic tasks).
        material_kind = str(blueprint.get("material_kind") or "")
        if not artifacts_enabled:
            acquired = [
                str(m.get("material_id") or "")
                for m in materials
                if m.get("origin") == "acquired_existing"
            ]
            if acquired:
                errors.append(
                    "Cannot report ready: material(s) "
                    f"{', '.join(acquired)} require origin='acquired_existing', but verified "
                    "artifact transfer is unavailable prior to V5D. Use status='blocked' or "
                    "'incomplete_budget' with a blocking open_gap, or use a charter-permitted "
                    "faithful_reduction / synthetic strategy."
                )
        if material_kind == "real_material" and not evidence and not local_probes:
            errors.append(
                "Cannot report ready for material_kind='real_material' without supporting "
                "evidence or local_probes."
            )

    return errors


def validate_finish_payload(
    args: dict[str, Any],
    *,
    mode: str,
    charter: dict[str, Any] | None = None,
    contract_version: str = "v4",
    requirement_inventory: list[dict[str, Any]] | None = None,
    policy_overrides: dict[str, dict[str, Any]] | None = None,
    artifacts_enabled: bool = False,
) -> list[str]:
    """Structural + coverage integrity checks. Returns error messages."""
    norm = normalize_contract_version(contract_version)
    schema = finish_schema_for_mode(mode, contract_version=norm)
    validator = jsonschema.Draft7Validator(schema)
    schema_errors = sorted(
        validator.iter_errors(args),
        key=lambda e: ([str(p) for p in e.absolute_path], e.message),
    )
    if schema_errors:
        formatted = [_format_schema_error(e) for e in schema_errors[:MAX_VALIDATION_ERRORS]]
        remaining = len(schema_errors) - len(formatted)
        if remaining > 0:
            formatted.append(f"... and {remaining} more schema error(s).")
        return formatted
    if norm == "v5":
        return _validate_v5_finish_semantics(
            args,
            charter=charter,
            requirement_inventory=requirement_inventory,
            policy_overrides=policy_overrides,
            artifacts_enabled=artifacts_enabled,
        )
    if mode != "planner" or charter is None:
        return []
    errors: list[str] = []
    evidence = args.get("evidence") or []
    coverage = args.get("requirement_coverage") or []
    expected = expected_requirement_refs(charter)
    expected_set = set(expected)
    seen: set[str] = set()
    unknown_refs: list[str] = []
    for row in coverage:
        ref = str(row.get("requirement_ref") or "")
        if ref in seen:
            errors.append(
                f"requirement_coverage contains {ref!r} twice. Include it only once."
            )
        seen.add(ref)
        if ref not in expected_set:
            unknown_refs.append(ref)
        for idx in row.get("evidence_indices") or []:
            if not isinstance(idx, int) or idx < 0 or idx >= len(evidence):
                if len(evidence) == 0:
                    errors.append(
                        f"{ref} references evidence[{idx}], but the evidence array is empty."
                    )
                else:
                    errors.append(
                        f"{ref} references evidence[{idx}], but the evidence array has "
                        f"{len(evidence)} entries (valid indices: 0-{len(evidence) - 1})."
                    )
        if (
            row.get("status") == "supported"
            and ref.startswith("required_mechanisms[")
            and not (row.get("evidence_indices") or [])
        ):
            # Source-dependent mechanism claims need evidence indices.
            # Design/supplied constraints may be supported without citations.
            errors.append(
                f"{ref} is marked supported but has no evidence_indices. "
                "Cite supporting evidence or revise the assessment."
            )
    if unknown_refs:
        valid_list = ", ".join(expected)
        for ref in unknown_refs:
            errors.append(
                f"Unknown requirement_ref {ref!r}. Valid references: {valid_list}."
            )
    missing = [ref for ref in expected if ref not in seen]
    if missing:
        errors.append("Missing requirement_coverage entries: " + ", ".join(missing) + ".")
    status = str(args.get("status") or "")
    if status == "ready":
        by_ref = {str(r.get("requirement_ref")): r for r in coverage}
        for ref in mandatory_requirement_refs(charter):
            row = by_ref.get(ref)
            if row is None or row.get("status") != "supported":
                actual = "missing" if row is None else str(row.get("status"))
                errors.append(
                    f"Cannot report ready: {ref} is {actual}. Use existing supporting "
                    "evidence if available, otherwise choose an incomplete status."
                )
        materials = args.get("materials") or []
        if not any(m.get("role") == "primary" for m in materials):
            errors.append(
                "Cannot report ready: materials contains no entry with role='primary'. "
                "Select an existing registered primary source or revise the status."
            )
    return errors


def verify_cross_run_sources_with_metadata(
    args: dict[str, Any],
    *,
    campaign_id: str,
    campaigns_dir: Path,
    authorized_run_ids: set[str],
    verify_v4_materials: bool = False,
    enforce_quote_length: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve and verify cross-run source citations, returning host metadata + errors."""
    errors: list[str] = []
    verified_sources: list[dict[str, Any]] = []
    campaigns_dir = Path(campaigns_dir)
    catalog = CampaignCatalog(campaigns_dir)
    try:
        evidence = args.get("evidence") or []
        for index, item in enumerate(evidence):
            if not isinstance(item, dict):
                errors.append(f"evidence[{index}] must be an object.")
                continue
            run_id = str(item.get("run_id") or "")
            source_id = str(item.get("source_id") or "")
            quote = str(item.get("quote") or "")
            claim = str(item.get("claim") or "")
            where = f"evidence[{index}]"
            if run_id not in authorized_run_ids:
                errors.append(
                    f"{where}.run_id {run_id!r} does not identify a research run in this campaign."
                )
                continue
            record, sources_root, err = _resolve_source_record(
                catalog, campaign_id, run_id, source_id
            )
            if err:
                errors.append(
                    f"{where}.source_id {source_id!r} was not registered in run {run_id!r} ({err})."
                )
                continue
            assert record is not None and sources_root is not None
            verified, check_errors, _, _ = check_evidence(
                [{"claim": claim, "source_id": source_id, "quote": quote}],
                {source_id: record},
                sources_root,
                enforce_quote_length=enforce_quote_length,
            )
            if check_errors:
                for ce in check_errors:
                    code = ce.get("code")
                    if code == "quote_too_long":
                        errors.append(
                            f"{where}.quote has {len(quote):,} characters; maximum is 1,000."
                        )
                    elif code == "quote_too_short":
                        errors.append(
                            f"{where}.quote has {len(quote)} characters; minimum is 16."
                        )
                    elif code == "quote_not_verbatim":
                        errors.append(
                            f"{where}.quote is not a verbatim passage from "
                            f"{run_id}/{source_id}. Recheck or remove this finding."
                        )
                    else:
                        errors.append(f"{where}: {ce.get('message') or code}")
            elif not verified:
                errors.append(
                    f"{where}.quote could not be verified against {run_id}/{source_id}."
                )
            else:
                verified_sources.append(
                    {
                        "evidence_index": index,
                        "run_id": run_id,
                        "source_id": source_id,
                        "url": record.get("url") or "",
                        "sha256": record.get("sha256") or "",
                    }
                )
        if verify_v4_materials:
            for index, item in enumerate(args.get("materials") or []):
                if not isinstance(item, dict):
                    errors.append(f"materials[{index}] must be an object.")
                    continue
                run_id = str(item.get("run_id") or "")
                source_id = str(item.get("source_id") or "")
                where = f"materials[{index}]"
                if run_id not in authorized_run_ids:
                    errors.append(
                        f"{where}.run_id {run_id!r} does not identify a research run "
                        "in this campaign."
                    )
                    continue
                _record, _root, err = _resolve_source_record(
                    catalog, campaign_id, run_id, source_id
                )
                if err:
                    errors.append(
                        f"{where} references {run_id}/{source_id}, which cannot be resolved "
                        f"in this campaign ({err})."
                    )
    finally:
        catalog.close()
    return verified_sources, errors


def verify_cross_run_citations(
    args: dict[str, Any],
    *,
    campaign_id: str,
    campaigns_dir: Path,
    authorized_run_ids: set[str],
) -> list[str]:
    """Resolve evidence and V4 materials against campaign-trusted source records."""
    _verified, errors = verify_cross_run_sources_with_metadata(
        args,
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        authorized_run_ids=authorized_run_ids,
        verify_v4_materials=True,
    )
    return errors


def _resolve_source_record(
    catalog: CampaignCatalog,
    campaign_id: str,
    run_id: str,
    source_id: str,
) -> tuple[dict[str, str] | None, Path | None, str | None]:
    row = catalog._conn.execute(
        "SELECT out_dir FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    out_dir = Path(row["out_dir"]) if row is not None else None

    try:
        snap = catalog.get_snapshot(campaign_id, run_id, source_id)
    except SourceError as exc:
        snap = None
        snap_err = str(exc)
    else:
        snap_err = None
    if snap is not None:
        sha = str(snap["content_sha256"])
        if out_dir is None:
            return None, None, f"unknown out_dir for run {run_id!r}"
        sources_root = out_dir / "sources"
        record = {
            "source_id": source_id,
            "url": str(snap.get("url") or snap.get("origin_url") or ""),
            "sha256": sha,
        }
        try:
            # Prefer disk bytes; also confirm snapshot text matches hash.
            disk = read_source(sources_root, sha)
            if disk != snap.get("text") and hashlib.sha256(
                str(snap.get("text") or "").encode()
            ).hexdigest() != sha:
                return None, None, "snapshot text does not match content_sha256"
        except (OSError, SourceError) as exc:
            return None, None, f"snapshot unreadable ({exc})"
        return record, sources_root, None

    # Fallback: authorized run-local index (e.g. workspace-origin not indexed).
    if out_dir is None:
        return None, None, snap_err or f"unknown run_id {run_id!r}"
    index_path = out_dir / "sources" / "index.jsonl"
    if not index_path.is_file():
        return None, None, snap_err or f"no source index for {run_id}"
    try:
        for line in index_path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if str(record.get("source_id") or "") != source_id:
                continue
            sources_root = out_dir / "sources"
            return (
                {
                    "source_id": source_id,
                    "url": str(record.get("url") or ""),
                    "sha256": str(record.get("sha256") or ""),
                },
                sources_root,
                None,
            )
    except (OSError, json.JSONDecodeError) as exc:
        return None, None, f"run-local index unreadable ({exc})"
    return None, None, snap_err or f"source_id {source_id!r} not found in {run_id}"


def verify_cross_run_probes(
    args: dict[str, Any],
    *,
    campaign_id: str,
    campaigns_dir: Path | None,
    authorized_run_ids: set[str],
    resolve_execution: ExecutionResolver | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify submitted cross-run ``local_probes`` against campaign execution storage.

    Fails closed if neither ``campaigns_dir`` nor ``resolve_execution`` is supplied.
    Returns ``(verified_probes, error_messages)``.
    """
    probes = args.get("local_probes")
    if probes is None or probes == []:
        return [], []
    if resolve_execution is not None:
        verified, structured, _valid = validate_local_probes(
            probes,
            resolve_execution=resolve_execution,
            authorized_run_ids=authorized_run_ids,
            require_run_id=True,
        )
        return verified, [str(e.get("message") or e.get("code")) for e in structured]
    if campaigns_dir is None:
        return [], [
            "Cannot verify local_probes: trusted campaign storage (campaigns_dir) is missing."
        ]
    catalog = CampaignCatalog(Path(campaigns_dir))
    try:
        def _resolve(rid: str, eid: str) -> tuple[dict[str, Any] | None, Path | None, str | None]:
            return catalog.resolve_execution_for_campaign(campaign_id, rid, eid)

        verified, structured, _valid = validate_local_probes(
            probes,
            resolve_execution=_resolve,
            authorized_run_ids=authorized_run_ids,
            require_run_id=True,
        )
        return verified, [str(e.get("message") or e.get("code")) for e in structured]
    finally:
        catalog.close()


def verify_campaign_output(output_path: Path, campaigns_dir: Path) -> list[str]:
    """Offline re-verification of a saved supervisor campaign output JSON.

    Dispatches by ``contract_version`` (never by field count) and rechecks
    structural payload, cross-run citations, and cross-run probes against stored
    snapshots in ``campaigns_dir``.
    """
    try:
        doc = json.loads(Path(output_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"campaign output unreadable: {exc}"]
    if not isinstance(doc, dict):
        return ["campaign output must be a JSON object"]

    result = doc.get("result") if isinstance(doc.get("result"), dict) else doc
    if (
        doc.get("validated") is False
        or result.get("validated") is False
        or result.get("output_contract_incomplete") is True
    ):
        raw_failed = result.get("failed_checks") or doc.get("failed_checks") or []
        errs = [
            "campaign output is unvalidated (final finish_campaign failed host validation; "
            "output contract may be incomplete)"
        ]
        if isinstance(raw_failed, list):
            errs.extend(f"failed check: {item}" for item in raw_failed)
        return errs
    campaign_id = str(result.get("campaign_id") or doc.get("campaign_id") or "")
    if not campaign_id:
        return ["campaign output missing campaign_id"]
    raw_version = result.get("contract_version") or doc.get("contract_version") or "v4"
    try:
        norm_version = normalize_contract_version(str(raw_version))
    except ValueError as exc:
        return [str(exc)]
    mode = str(result.get("mode") or ("planner" if result.get("charter") else "legacy"))
    charter = result.get("charter") if isinstance(result.get("charter"), dict) else None

    if norm_version == "v5" and charter is not None:
        recorded_sha = str(result.get("charter_sha256") or "")
        expected_sha = canonical_charter_sha256(charter)
        if recorded_sha and recorded_sha != expected_sha:
            return [
                f"charter_sha256 mismatch: recorded {recorded_sha[:12]} "
                f"!= actual {expected_sha[:12]}"
            ]

    # Strip host-attached metadata keys before schema validation.
    schema = finish_schema_for_mode(mode, contract_version=norm_version)
    model_keys = set(schema["properties"].keys())
    payload = {k: v for k, v in result.items() if k in model_keys}

    binding = result.get("quality_review_binding")
    if binding is not None:
        binding_errors = verify_quality_review_binding(binding, payload)
        if binding_errors:
            return binding_errors

    inventory = (
        result.get("requirement_inventory")
        if isinstance(result.get("requirement_inventory"), list)
        else None
    )
    errors = validate_finish_payload(
        payload,
        mode=mode,
        charter=charter,
        contract_version=norm_version,
        requirement_inventory=inventory,
    )
    if errors:
        return errors

    catalog = CampaignCatalog(Path(campaigns_dir))
    try:
        rows = catalog._conn.execute(
            "SELECT run_id FROM campaign_runs WHERE campaign_id = ?", (campaign_id,)
        ).fetchall()
        authorized = {str(r["run_id"]) for r in rows}
    finally:
        catalog.close()

    # Check source citations (and V4 materials with run_id/source_id).
    if payload.get("evidence") or (
        norm_version != "v5" and payload.get("materials")
    ):
        _vs, cite_errs = verify_cross_run_sources_with_metadata(
            payload,
            campaign_id=campaign_id,
            campaigns_dir=Path(campaigns_dir),
            authorized_run_ids=authorized,
            verify_v4_materials=(norm_version != "v5"),
            enforce_quote_length=not is_v5_contract(norm_version),
        )
        errors.extend(cite_errs)
    if is_v5_contract(norm_version) and payload.get("local_probes"):
        _verified, probe_errs = verify_cross_run_probes(
            payload,
            campaign_id=campaign_id,
            campaigns_dir=Path(campaigns_dir),
            authorized_run_ids=authorized,
        )
        errors.extend(probe_errs)
    return errors
