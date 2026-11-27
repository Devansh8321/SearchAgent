"""V5.1 finish payload validation and offline campaign verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jsonschema

from .agent import check_evidence
from .campaign import CampaignCatalog
from .planner import (
    PlannerBriefError,
    build_requirement_inventory,
    canonical_brief_sha256,
    validate_planner_brief,
)
from .probes import ExecutionError, ExecutionResolver, validate_local_probes
from .run_meta import normalize_contract_version
from .sources import SourceError, read_source

FINISH_V5_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "finish_v5.json"


def load_finish_v5_schema() -> dict[str, Any]:
    """Load the consolidated 18-field V5 finish JSON Schema."""
    return json.loads(FINISH_V5_SCHEMA_PATH.read_text(encoding="utf-8"))

def finish_schema() -> dict[str, Any]:
    """The only finish schema: the consolidated V5.1 candidate (finish_v5.json)."""
    return load_finish_v5_schema()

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
    review = binding.get("review")
    if not isinstance(review, dict) or not review:
        errors.append("quality_review_binding is missing the reviewed record")
    else:
        if review_record_sha256(review) != binding.get("review_sha256"):
            errors.append("quality review record digest mismatch: the review was altered")
        if review.get("revision") != binding.get("revision"):
            errors.append(
                f"quality review was issued for revision {review.get('revision')!r}, "
                f"but the finalized revision is {binding.get('revision')!r}"
            )
        if review.get("review_id") != binding.get("review_id"):
            errors.append("quality review id does not match the binding")
        if review.get("decision") != binding.get("decision"):
            errors.append("quality review decision does not match the binding")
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


def review_record_sha256(review: dict[str, Any]) -> str:
    """Digest of one host-recorded quality review (sorted keys, compact JSON)."""
    blob = json.dumps(review, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    """Stable digest of a model-submitted finish payload (sorted keys, compact JSON)."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def expected_requirement_refs(inventory: list[dict[str, Any]]) -> list[str]:
    """Every host inventory reference, in inventory order."""
    return [str(item["requirement_ref"]) for item in inventory]


def mandatory_requirement_refs(inventory: list[dict[str, Any]]) -> set[str]:
    """Inventory references the host marks mandatory (policy, not model-controlled)."""
    return {str(item["requirement_ref"]) for item in inventory if item.get("mandatory")}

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


def _check_primary_designation(
    mat: dict[str, Any],
    *,
    index: int,
    role: str,
    evidence: list[Any],
    errors: list[str],
) -> None:
    """Optional ``primary_evidence_indices``: the subset of supporting evidence that identifies
    the material's own case or implementation (V5.1 memory refinement, section 5.2).

    Absent or empty means identity is unresolved for comparison. It never makes all supporting
    evidence primary. Probe-only primary material needs no designation.
    """
    mid = str(mat.get("material_id") or "")
    designation = mat.get("primary_evidence_indices")
    if not designation:
        return
    owner = f"materials[{index}] ({mid})"
    if role != "primary":
        errors.append(
            f"{owner} declares primary_evidence_indices but research_role={role or 'unset'!r}. "
            "The primary designation applies only to research_role='primary'."
        )
    _check_index_bounds(
        designation,
        array_len=len(evidence),
        owner=owner,
        target_name="evidence",
        errors=errors,
    )
    supporting = set(mat.get("evidence_indices") or [])
    outside = [idx for idx in designation if idx not in supporting]
    if outside:
        errors.append(
            f"{owner} primary_evidence_indices {outside} are not listed in its evidence_indices. "
            "The primary designation must be a subset of the material's supporting evidence."
        )


_MIB = 1024 * 1024


def _exceeds(value: Any, bound: Any) -> bool:
    """True only when both are numbers and value is above bound (missing values are checked
    by the schema, not here)."""
    return (
        isinstance(value, (int, float))
        and isinstance(bound, (int, float))
        and value > bound
    )


def _check_resource_proposal(
    proposal: dict[str, Any],
    *,
    planner_brief: dict[str, Any] | None,
    errors: list[str],
) -> None:
    """Ceiling and reservation checks for the model's target-resource proposal.

    The planner's frozen ``environment_contract`` is the target ceiling: refined limits may
    tighten it but never enlarge it (no autonomous enlargement). Requests are reservations
    and must fit inside the limit they reserve against. The planner estimate itself lives in
    the host-held brief and is not editable through this payload.
    """
    if not proposal:
        return
    cpu_limit = proposal.get("cpu_limit")
    mem_limit = proposal.get("memory_mib_limit")
    cpu_request = proposal.get("cpu_request")
    mem_request = proposal.get("memory_mib_request")
    if _exceeds(cpu_request, cpu_limit):
        errors.append(
            "resource_proposal.cpu_request must be <= cpu_limit (a reservation cannot "
            "exceed the execution ceiling)."
        )
    if _exceeds(mem_request, mem_limit):
        errors.append(
            "resource_proposal.memory_mib_request must be <= memory_mib_limit (a "
            "reservation cannot exceed the execution ceiling)."
        )
    if planner_brief is None:
        return
    env = planner_brief.get("environment_contract") or {}
    ceiling_cpu = env.get("cpu_limit")
    ceiling_mem = env.get("memory_mib_limit")
    if _exceeds(cpu_limit, ceiling_cpu):
        errors.append(
            f"resource_proposal.cpu_limit {cpu_limit} exceeds the frozen "
            f"environment_contract.cpu_limit {ceiling_cpu}. Refine within the target ceiling."
        )
    if _exceeds(mem_limit, ceiling_mem):
        errors.append(
            f"resource_proposal.memory_mib_limit {mem_limit} exceeds the frozen "
            f"environment_contract.memory_mib_limit {ceiling_mem}. Refine within the "
            "target ceiling."
        )
    disk_mib = proposal.get("disk_mib")
    workspace_total = env.get("workspace_total_bytes")
    if isinstance(disk_mib, (int, float)) and isinstance(workspace_total, (int, float)) and (
        disk_mib * _MIB > workspace_total
    ):
        errors.append(
            f"resource_proposal.disk_mib {disk_mib} exceeds the declared "
            f"environment_contract.workspace_total_bytes ({workspace_total} bytes)."
        )


def _validate_v5_finish_semantics(
    args: dict[str, Any],
    *,
    planner_brief: dict[str, Any] | None,
    requirement_inventory: list[dict[str, Any]] | None,
    policy_overrides: dict[str, dict[str, Any]] | None,
    artifacts_enabled: bool,
) -> list[str]:
    """Structural, provenance and proportional readiness checks for a V5.1 payload."""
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
            build_requirement_inventory(planner_brief, policy_overrides=policy_overrides)
            if planner_brief is not None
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
        role = str(mat.get("research_role") or "")
        has_links = bool(mat.get("evidence_indices") or mat.get("probe_indices"))
        if role == "primary" and not has_links:
            errors.append(
                f"materials[{i}] ({mid}) is research_role='primary' but links no evidence or "
                "probe. A primary material must be tied to the verified research record that "
                "informs its construction choice; otherwise use 'background' or 'constructed'."
            )
        if role == "constructed" and mat.get("origin") == "acquired_existing":
            errors.append(
                f"materials[{i}] ({mid}) is research_role='constructed' but origin="
                "'acquired_existing'. Acquired artifacts are existing material, not "
                "author-built fixtures."
            )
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
        _check_primary_designation(mat, index=i, role=role, evidence=evidence, errors=errors)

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
            "Link the supporting local probe or use basis='estimate' / 'supplied'."
        )
    _check_resource_proposal(resource_proposal, planner_brief=planner_brief, errors=errors)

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
                    "'incomplete_budget' with a blocking open_gap, or use a brief-permitted "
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
    planner_brief: dict[str, Any] | None = None,
    requirement_inventory: list[dict[str, Any]] | None = None,
    policy_overrides: dict[str, dict[str, Any]] | None = None,
    artifacts_enabled: bool = False,
) -> list[str]:
    """Schema, coverage, basis and readiness checks for a V5.1 finish payload.

    The inventory is the campaign-held host inventory when supplied; otherwise it is
    regenerated from ``planner_brief``. Returns error messages (empty when valid).
    """
    if requirement_inventory is None:
        if planner_brief is None:
            raise ValueError(
                "validate_finish_payload requires planner_brief or requirement_inventory"
            )
        requirement_inventory = build_requirement_inventory(
            planner_brief, policy_overrides=policy_overrides
        )
    validator = jsonschema.Draft7Validator(finish_schema())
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
    return _validate_v5_finish_semantics(
        args,
        planner_brief=planner_brief,
        requirement_inventory=requirement_inventory,
        policy_overrides=policy_overrides,
        artifacts_enabled=artifacts_enabled,
    )



def verify_cross_run_sources_with_metadata(
    args: dict[str, Any],
    *,
    campaign_id: str,
    campaigns_dir: Path,
    authorized_run_ids: set[str],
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
    finally:
        catalog.close()
    return verified_sources, errors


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
    """Offline re-verification of a saved V5.1 campaign output JSON.

    The saved result must carry the full upstream ``planner_brief``. The host regenerates
    the canonical brief hash and the policy-enriched inventory from it; stored values are
    accepted only when they match. It then checks the quality-review binding against the
    exact finalized payload and brief, the structural payload, and every source and probe
    reference against authorized campaign records.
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
    raw_version = result.get("contract_version") or doc.get("contract_version")
    if raw_version is None:
        return ["campaign output has no contract_version; V5.1 output must declare '5.1'"]
    try:
        normalize_contract_version(str(raw_version))
    except ValueError as exc:
        return [str(exc)]

    brief_raw = result.get("planner_brief")
    if not isinstance(brief_raw, dict):
        return ["campaign output has no planner_brief; the full upstream brief is required"]
    try:
        brief = validate_planner_brief(brief_raw)
    except PlannerBriefError as exc:
        return [f"planner_brief invalid: {message}" for message in exc.errors]

    actual_sha = canonical_brief_sha256(brief)
    recorded_sha = str(result.get("planner_brief_sha256") or "")
    if recorded_sha != actual_sha:
        return [
            f"planner_brief_sha256 mismatch: recorded {recorded_sha[:12] or '<missing>'} "
            f"!= actual {actual_sha[:12]}"
        ]
    inventory = build_requirement_inventory(brief)
    if result.get("requirement_inventory") != inventory:
        return ["requirement_inventory does not match the inventory regenerated from planner_brief"]

    model_keys = set(finish_schema()["properties"].keys())
    payload = {k: v for k, v in result.items() if k in model_keys}

    binding = result.get("quality_review_binding")
    if binding is None:
        return ["quality_review_binding is required for a V5.1 output"]
    binding_errors = verify_quality_review_binding(binding, payload)
    if binding_errors:
        return binding_errors
    if binding.get("planner_brief_sha256") != actual_sha:
        return ["quality_review_binding was issued for a different planner_brief"]

    errors = validate_finish_payload(payload, planner_brief=brief, requirement_inventory=inventory)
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
    try:
        return [*errors, *_verify_stored_citations(
            payload, campaign_id, Path(campaigns_dir), authorized
        )]
    except (SourceError, ExecutionError, OSError, ValueError) as exc:
        return [*errors, f"stored record verification failed: {exc}"]


def _verify_stored_citations(
    payload: dict[str, Any],
    campaign_id: str,
    campaigns_dir: Path,
    authorized: set[str],
) -> list[str]:
    errors: list[str] = []
    if payload.get("evidence"):
        _vs, cite_errs = verify_cross_run_sources_with_metadata(
            payload,
            campaign_id=campaign_id,
            campaigns_dir=campaigns_dir,
            authorized_run_ids=authorized,
            enforce_quote_length=False,
        )
        errors.extend(cite_errs)
    if payload.get("local_probes"):
        _verified, probe_errs = verify_cross_run_probes(
            payload,
            campaign_id=campaign_id,
            campaigns_dir=campaigns_dir,
            authorized_run_ids=authorized,
        )
        errors.extend(probe_errs)
    return errors

