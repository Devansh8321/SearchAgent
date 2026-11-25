"""V4 provisional finish schema and host-side acceptance checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jsonschema

from .agent import check_evidence
from .campaign import CampaignCatalog
from .sources import SourceError, read_source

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


def finish_schema_for_mode(mode: str) -> dict[str, Any]:
    return FINISH_SCHEMA_V4 if mode == "planner" else FINISH_SCHEMA_LEGACY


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
    refs = {f"required_mechanisms[{i}]" for i, _ in enumerate(charter.get("required_mechanisms") or [])}
    constraints = charter.get("constraints") or {}
    if isinstance(constraints, dict):
        for key in constraints:
            if str(key).startswith("proposed_"):
                continue
            refs.add(f"constraints.{key}")
    return refs


def validate_finish_payload(
    args: dict[str, Any],
    *,
    mode: str,
    charter: dict[str, Any] | None = None,
) -> list[str]:
    """Structural + coverage integrity checks. Returns error messages."""
    schema = finish_schema_for_mode(mode)
    try:
        jsonschema.validate(args, schema)
    except jsonschema.ValidationError as exc:
        return [exc.message]
    if mode != "planner" or charter is None:
        return []
    errors: list[str] = []
    evidence = args.get("evidence") or []
    coverage = args.get("requirement_coverage") or []
    expected = expected_requirement_refs(charter)
    seen: set[str] = set()
    for row in coverage:
        ref = str(row.get("requirement_ref") or "")
        if ref in seen:
            errors.append(f"duplicate requirement_ref {ref!r}")
        seen.add(ref)
        if ref not in expected:
            errors.append(f"unknown requirement_ref {ref!r}")
        for idx in row.get("evidence_indices") or []:
            if not isinstance(idx, int) or idx < 0 or idx >= len(evidence):
                errors.append(f"requirement_ref {ref!r} has out-of-range evidence index {idx}")
        if row.get("status") == "supported" and ref.startswith("required_mechanisms["):
            if not (row.get("evidence_indices") or []):
                # Source-dependent mechanism claims need evidence indices.
                # Design/supplied constraints may be supported without citations.
                errors.append(
                    f"requirement_ref {ref!r} status=supported requires evidence_indices"
                )
    missing = [ref for ref in expected if ref not in seen]
    if missing:
        errors.append("requirement_coverage missing refs: " + ", ".join(missing))
    status = str(args.get("status") or "")
    if status == "ready":
        by_ref = {str(r.get("requirement_ref")): r for r in coverage}
        for ref in mandatory_requirement_refs(charter):
            row = by_ref.get(ref)
            if row is None or row.get("status") != "supported":
                errors.append(
                    f"ready requires mandatory {ref} status=supported "
                    f"(got {None if row is None else row.get('status')})"
                )
        materials = args.get("materials") or []
        if not any(m.get("role") == "primary" for m in materials):
            errors.append("ready requires at least one materials entry with role=primary")
    return errors


def verify_cross_run_citations(
    args: dict[str, Any],
    *,
    campaign_id: str,
    campaigns_dir: Path,
    authorized_run_ids: set[str],
) -> list[str]:
    """Resolve evidence and materials against campaign-trusted source records."""
    errors: list[str] = []
    campaigns_dir = Path(campaigns_dir)
    catalog = CampaignCatalog(campaigns_dir)
    try:
        evidence = args.get("evidence") or []
        for index, item in enumerate(evidence):
            if not isinstance(item, dict):
                errors.append(f"evidence[{index}] must be an object")
                continue
            run_id = str(item.get("run_id") or "")
            source_id = str(item.get("source_id") or "")
            quote = str(item.get("quote") or "")
            claim = str(item.get("claim") or "")
            where = f"evidence[{index}]"
            if run_id not in authorized_run_ids:
                errors.append(f"{where}.run_id {run_id!r} is not part of this campaign")
                continue
            record, sources_root, err = _resolve_source_record(
                catalog, campaign_id, run_id, source_id
            )
            if err:
                errors.append(f"{where}: {err}")
                continue
            assert record is not None and sources_root is not None
            verified, check_errors, _, _ = check_evidence(
                [{"claim": claim, "source_id": source_id, "quote": quote}],
                {source_id: record},
                sources_root,
            )
            if check_errors:
                for ce in check_errors:
                    errors.append(f"{where}: {ce.get('message') or ce.get('code')}")
            elif not verified:
                errors.append(f"{where}: quote verification failed")
        for index, item in enumerate(args.get("materials") or []):
            if not isinstance(item, dict):
                errors.append(f"materials[{index}] must be an object")
                continue
            run_id = str(item.get("run_id") or "")
            source_id = str(item.get("source_id") or "")
            where = f"materials[{index}]"
            if run_id not in authorized_run_ids:
                errors.append(f"{where}.run_id {run_id!r} is not part of this campaign")
                continue
            _record, _root, err = _resolve_source_record(
                catalog, campaign_id, run_id, source_id
            )
            if err:
                errors.append(f"{where}: {err}")
    finally:
        catalog.close()
    return errors


def _resolve_source_record(
    catalog: CampaignCatalog,
    campaign_id: str,
    run_id: str,
    source_id: str,
) -> tuple[dict[str, str] | None, Path | None, str | None]:
    row = catalog._conn.execute(  # noqa: SLF001 — trusted host path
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
