"""Same-brief campaign summaries and history (V5.1 memory refinement; Section 13.2 and follow-up
Section 2).

History is navigation guidance for repeated runs of one exact planner brief. It is keyed by the
canonical full brief hash. Every campaign that finishes with an output file leaves a compact
summary here: each delegated investigation with its examined items, established findings and
limitations; researcher directions with their dispositions; and, for verified ``ready`` campaigns
only, the designated primary materials, background sources and blueprint decisions. Nonready
campaigns are kept as nonready. Their leads can guide later exploration, but they never establish
a prior accepted selection.

History is never evidence. The current campaign must re-establish every claim it uses under its
own source and probe rules, and history never supplies citable source or execution IDs.

Storage reuses the existing campaign catalog (``campaign_outcomes``). A recorded summary is only
trusted when all of the following hold: the summary digest matches, the summary is the current
schema and agrees with its row, and the saved campaign output still hashes to the digest recorded
for it and carries the same campaign and brief identity. Each row is checked on its own, so a
corrupt row is reported and excluded without affecting valid rows.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .campaign import CampaignCatalog
from .directions import normalize_directions
from .sources import is_blocked

HISTORY_SCHEMA = "same-brief-history.v2"
SUMMARY_SCHEMA = "campaign-summary.v2"

# Storage limits. Stored summaries keep complete identity lists; these caps are defensive only,
# and every omission is counted in the summary's ``omissions`` block.
STORED_TEXT_CHARS = 2_000
STORED_ITEM_CHARS = 400
MAX_STORED_ITEMS = 256

# Rendering limits. These bound the prompt text only and never change stored records.
MAX_CONTRIBUTIONS_PER_MATERIAL = 6
MAX_DESCRIPTION_CHARS = 200
MAX_OBSERVATION_CHARS = 300
MAX_RATIONALE_CHARS = 400
MAX_AGGREGATE_IDENTITIES = 24
MAX_AGGREGATE_DIRECTIONS = 24
MAX_DETAILED_CAMPAIGNS = 4
MAX_OBSERVATION_LINES = 8
MAX_HISTORY_TEXT_CHARS = 6_000
OUTCOME_STATUSES = ("ready", "incomplete", "failed")

# ``ref`` is deliberately not stripped: it can carry a branch or revision, and a meaningful
# revision difference must not be collapsed into a false overlap.
_TRACKING_PARAM = re.compile(r"^(utm_.*|fbclid|gclid|ref_src)$", re.IGNORECASE)
_BLUEPRINT_TEXT_FIELDS = (
    "professional_goal", "initial_state", "difficulty_crux", "material_rationale",
)
_BLUEPRINT_LIST_FIELDS = ("deliverables", "acceptance_evidence")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_source_identity(url: str) -> str:
    """Stable identity for a source URL: scheme/host case, default port, www, trailing slash,
    fragment and tracking parameters are normalized away. Empty string when not a URL."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        return ""
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if not scheme or not host:
        return ""
    if host.startswith("www."):
        host = host[4:]
    default_port = {"http": 80, "https": 443}.get(scheme)
    netloc = host if port in (None, default_port) else f"{host}:{port}"
    path = parts.path or "/"
    if len(path) > 1:
        path = path.rstrip("/")
    query = urlencode(
        sorted(
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not _TRACKING_PARAM.match(key)
        )
    )
    return urlunsplit((scheme, netloc, path, query, ""))


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: max(0, limit - 1)].rstrip() + "…"


def _strings(value: Any, limit: int = STORED_ITEM_CHARS) -> list[str]:
    if not isinstance(value, list):
        return []
    return [_clip(item, limit) for item in value if isinstance(item, str) and item.strip()]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _seed_of(result: dict[str, Any]) -> dict[str, Any]:
    """The finished seed inside a saved campaign output. Accepts a bare seed too."""
    inner = result.get("result")
    return inner if isinstance(inner, dict) else result


def _envelopes(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-run research envelopes recorded in the saved output's progress block."""
    progress = result.get("progress")
    rows = progress.get("run_envelopes") if isinstance(progress, dict) else None
    return [row for row in rows or [] if isinstance(row, dict)]


def campaign_identity(result: dict[str, Any]) -> tuple[str, str]:
    seed = _seed_of(result)
    campaign_id = str(result.get("campaign_id") or seed.get("campaign_id") or "")
    brief_sha256 = str(result.get("planner_brief_sha256") or seed.get("planner_brief_sha256") or "")
    return campaign_id, brief_sha256


def campaign_outcome_status(result: dict[str, Any], *, verified: bool) -> str:
    """``ready`` only for a validated, ready seed whose offline verification passed.

    ``incomplete`` covers any campaign that produced research handoffs or a draft but was not
    accepted. ``failed`` covers the rest. Only ``ready`` establishes prior selections.
    """
    seed = _seed_of(result)
    if result.get("validated") is True and seed.get("status") == "ready" and verified:
        return "ready"
    if _envelopes(result):
        return "incomplete"
    return "failed"


def _identities_for_indices(
    indices: list[Any],
    evidence: list[Any],
    catalog: CampaignCatalog,
    campaign_id: str,
) -> list[str]:
    """Canonical source identities of the evidence rows at ``indices``, in first-seen order."""
    identities: list[str] = []
    for index in indices:
        if not isinstance(index, int) or not 0 <= index < len(evidence):
            continue
        row = evidence[index]
        if not isinstance(row, dict):
            continue
        origin = catalog.source_identity(
            campaign_id, str(row.get("run_id") or ""), str(row.get("source_id") or "")
        )
        identity = canonical_source_identity(origin or "")
        if identity and identity not in identities:
            identities.append(identity)
    return identities


def material_identity_sets(
    material: dict[str, Any],
    evidence: list[Any],
    catalog: CampaignCatalog,
    campaign_id: str,
) -> tuple[list[str], list[str]]:
    """Primary-case identities and supporting-only identities of one material.

    Primary identities come only from ``primary_evidence_indices`` (V5.1 memory refinement
    Section 5). Every other linked evidence source is supporting context, even when it sits in
    the same material. A material without a designation has no primary identity.
    """
    primary = _identities_for_indices(
        material.get("primary_evidence_indices") or [], evidence, catalog, campaign_id
    )
    supporting = [
        identity
        for identity in _identities_for_indices(
            material.get("evidence_indices") or [], evidence, catalog, campaign_id
        )
        if identity not in primary
    ]
    return primary, supporting


def _contributions(material: dict[str, Any], artifacts: list[Any]) -> dict[str, Any]:
    """What a material contributes to the blueprint: its intended use and the artifacts it feeds."""
    material_id = material.get("material_id")
    uses = [
        {
            "artifact_id": str(item.get("artifact_id") or ""),
            "description": _clip(item.get("description"), STORED_ITEM_CHARS),
        }
        for item in artifacts
        if isinstance(item, dict) and item.get("material_id") == material_id
    ]
    return {
        "intended_use": _clip(material.get("intended_use"), STORED_ITEM_CHARS),
        "artifacts": uses[:MAX_CONTRIBUTIONS_PER_MATERIAL],
    }


def primary_material_summary(
    seed: dict[str, Any], catalog: CampaignCatalog, campaign_id: str
) -> list[dict[str, Any]]:
    """Primary materials of one saved seed with complete identity lists.

    A primary material is one whose ``research_role`` is ``primary``. Its ``identities`` are the
    designated primary identities only. Its ``supporting_identities`` are every other source it
    cites; those never establish primary-case membership. A probe-only or undesignated primary
    material has an empty identity list and stays unresolved; it still appears by description.
    """
    evidence = seed.get("evidence") or []
    artifacts = seed.get("artifacts") or []
    summary: list[dict[str, Any]] = []
    for material in seed.get("materials") or []:
        if not isinstance(material, dict) or material.get("research_role") != "primary":
            continue
        primary, supporting = material_identity_sets(material, evidence, catalog, campaign_id)
        summary.append(
            {
                "material_id": str(material.get("material_id") or ""),
                "description": _clip(material.get("description"), STORED_ITEM_CHARS),
                "identities": primary,
                "identity_resolution": "resolved" if primary else "unresolved",
                "supporting_identities": supporting,
                **_contributions(material, artifacts),
            }
        )
    return summary


def background_material_summary(
    seed: dict[str, Any], catalog: CampaignCatalog, campaign_id: str
) -> list[dict[str, Any]]:
    """Accepted background materials and their verified sources. Never primary identity."""
    evidence = seed.get("evidence") or []
    rows: list[dict[str, Any]] = []
    for material in seed.get("materials") or []:
        if not isinstance(material, dict) or material.get("research_role") != "background":
            continue
        primary, supporting = material_identity_sets(material, evidence, catalog, campaign_id)
        rows.append({
            "material_id": str(material.get("material_id") or ""),
            "description": _clip(material.get("description"), STORED_ITEM_CHARS),
            "identities": primary + supporting,
        })
    return rows[:MAX_STORED_ITEMS]


def blueprint_decisions(seed: dict[str, Any]) -> dict[str, Any]:
    """Concrete accepted blueprint decisions. ``private_answer_materials`` is deliberately
    excluded: answer-bearing content must never enter generation history."""
    blueprint = seed.get("task_blueprint")
    if not isinstance(blueprint, dict):
        return {}
    decisions: dict[str, Any] = {}
    for field in _BLUEPRINT_TEXT_FIELDS:
        text = _clip(blueprint.get(field), STORED_TEXT_CHARS)
        if text:
            decisions[field] = text
    for field in _BLUEPRINT_LIST_FIELDS:
        items = _strings(blueprint.get(field))
        if items:
            decisions[field] = items[:MAX_STORED_ITEMS]
    return decisions


def _open_gaps(seed: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for gap in seed.get("open_gaps") or []:
        if not isinstance(gap, dict):
            continue
        rows.append({
            "gap": _clip(gap.get("gap"), STORED_ITEM_CHARS),
            "blocking": bool(gap.get("blocking")),
            "reason": _clip(gap.get("reason"), STORED_ITEM_CHARS),
        })
    return rows[:MAX_STORED_ITEMS]


def _seed_identity_roles(
    seed: dict[str, Any], catalog: CampaignCatalog, campaign_id: str
) -> dict[str, set[str]]:
    """Map each source identity cited by the seed to the roles it plays there.

    ``primary``: designated primary identity. ``supporting``: cited by other evidence.
    ``unresolved``: cited by a primary material with no designation, so its case identity is
    unknown and must not be reported as primary or as merely supporting.
    """
    evidence = seed.get("evidence") or []
    roles: dict[str, set[str]] = {}
    for material in seed.get("materials") or []:
        if not isinstance(material, dict):
            continue
        primary, supporting = material_identity_sets(material, evidence, catalog, campaign_id)
        if material.get("research_role") == "primary":
            if primary:
                for identity in primary:
                    roles.setdefault(identity, set()).add(_ROLE_PRIMARY)
                for identity in supporting:
                    roles.setdefault(identity, set()).add(_ROLE_SUPPORTING)
            else:
                for identity in supporting:
                    roles.setdefault(identity, set()).add(_ROLE_UNRESOLVED)
            continue
        for identity in primary + supporting:
            roles.setdefault(identity, set()).add(_ROLE_SUPPORTING)
    return roles


_ROLE_PRIMARY = "primary"
_ROLE_SUPPORTING = "supporting"
_ROLE_UNRESOLVED = "unresolved"


def _final_seed_relation(
    identities: list[str], roles: dict[str, set[str]], accepted: bool
) -> str:
    """How a researcher direction relates to the accepted seed.

    Only a designated primary identity yields ``primary``. A source cited solely as supporting
    evidence yields ``non_primary_in_seed``; one cited under an undesignated primary material
    yields ``unknown``. Absence from the final seed is ``not_in_final_seed`` as a fact, never a
    rejection. A direction with no resolvable source identity stays ``unknown``.
    """
    if not accepted:
        return "no_accepted_seed"
    if not identities:
        return "unknown"
    merged: set[str] = set()
    for identity in identities:
        merged |= roles.get(identity, set())
    if _ROLE_PRIMARY in merged:
        return "primary"
    if _ROLE_UNRESOLVED in merged:
        return "unknown"
    if _ROLE_SUPPORTING in merged:
        return "non_primary_in_seed"
    return "not_in_final_seed"


def _direction_entries(
    result: dict[str, Any],
    *,
    catalog: CampaignCatalog,
    campaign_id: str,
    accepted: bool,
    roles: dict[str, set[str]],
) -> list[dict[str, Any]]:
    """Researcher directions across this campaign's runs, with the researcher's own disposition.

    The researcher's disposition is kept as submitted. The final-seed relation is a separate
    field, so researcher-level findings never overwrite the supervisor's material selection.
    """
    entries: list[dict[str, Any]] = []
    for envelope in _envelopes(result):
        run_id = str(envelope.get("run_id") or "")
        summary = envelope.get("investigation_summary")
        if not isinstance(summary, dict):
            continue
        for item in normalize_directions(summary.get("directions")):
            identities: list[str] = []
            unresolved = 0
            for source_id in item.get("source_ids") or []:
                identity = canonical_source_identity(
                    catalog.source_identity(campaign_id, run_id, source_id) or ""
                )
                if identity:
                    if identity not in identities:
                        identities.append(identity)
                else:
                    unresolved += 1
            entry: dict[str, Any] = {
                "run_id": run_id,
                "direction": item["direction"],
                "researcher_disposition": item["disposition"],
                "source_identities": identities,
                "final_seed_relation": _final_seed_relation(identities, roles, accepted),
            }
            if "reason" in item:
                entry["reason"] = item["reason"]
            if unresolved:
                entry["unresolved_source_refs"] = unresolved
            if item.get("execution_ids"):
                entry["execution_ids"] = list(item["execution_ids"])
            entries.append(entry)
    return entries


def _investigations(result: dict[str, Any]) -> list[dict[str, Any]]:
    """One record per delegated investigation, preserving what was actually reported.

    A run with no handoff keeps ``handoff_reported`` false and empty findings: a missing
    observation stays missing rather than being inferred.
    """
    rows: list[dict[str, Any]] = []
    for envelope in _envelopes(result):
        summary = envelope.get("investigation_summary")
        reported = isinstance(summary, dict)
        body = summary if reported else {}
        rows.append({
            "run_id": str(envelope.get("run_id") or ""),
            "status": str(envelope.get("status") or ""),
            "delegated_brief": _clip(envelope.get("brief"), STORED_TEXT_CHARS),
            "handoff_reported": reported,
            "examined": _strings(body.get("examined"))[:MAX_STORED_ITEMS],
            "established": _clip(body.get("established"), STORED_TEXT_CHARS),
            "limitations": _clip(body.get("limitations"), STORED_TEXT_CHARS),
        })
    return rows


def _store_list(items: list[Any], *, name: str, omissions: dict[str, int]) -> list[Any]:
    """Keep at most MAX_STORED_ITEMS entries and count what was dropped, never silently."""
    kept = items[:MAX_STORED_ITEMS]
    dropped = len(items) - len(kept)
    if dropped:
        omissions[name] = omissions.get(name, 0) + dropped
    return kept


def build_campaign_summary(
    result: dict[str, Any], *, catalog: CampaignCatalog, verified: bool
) -> dict[str, Any]:
    """Compact summary of one campaign, built only from its saved records.

    Uses the finished seed, the per-run envelopes in ``progress``, and catalog source identities.
    No model call. Missing rejection reasons stay missing; nothing is inferred.
    """
    seed = _seed_of(result)
    campaign_id, brief_sha256 = campaign_identity(result)
    status = campaign_outcome_status(result, verified=verified)
    accepted = status == "ready"
    roles = _seed_identity_roles(seed, catalog, campaign_id)
    omissions: dict[str, int] = {}
    directions = _direction_entries(
        result, catalog=catalog, campaign_id=campaign_id, accepted=accepted, roles=roles
    )
    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "campaign_id": campaign_id,
        "brief_sha256": brief_sha256,
        "outcome_status": status,
        "verified": bool(verified),
        "research_runs": len(_envelopes(result)),
        "investigations": _store_list(
            _investigations(result), name="investigations", omissions=omissions
        ),
        "directions": _store_list(directions, name="directions", omissions=omissions),
        "seed_open_gaps": _open_gaps(seed),
        "seed_limitations": _strings(seed.get("limitations"), STORED_TEXT_CHARS)[:MAX_STORED_ITEMS],
    }
    materials = _store_list(
        primary_material_summary(seed, catalog, campaign_id), name="materials", omissions=omissions
    )
    if accepted:
        summary["selected_primary_materials"] = materials
        summary["background_materials"] = background_material_summary(seed, catalog, campaign_id)
        summary["blueprint_decisions"] = blueprint_decisions(seed)
        rationale = _clip(seed.get("rationale"), STORED_TEXT_CHARS)
        if rationale:
            summary["decision_rationale"] = rationale
    else:
        # Draft material choices from a nonready campaign are candidates only.
        summary["draft_candidates"] = materials
    if omissions:
        summary["omissions"] = omissions
    return summary


def assess_diversity(
    summary: dict[str, Any], *, supplied_history: dict[str, Any] | None
) -> dict[str, Any]:
    """Conservative diversity report for repeated same-brief input (V5.1 Section 10).

    Compares this campaign's designated primary identities with the primary identities of the
    prior ready selections supplied to it. Deterministic code never emits ``distinct``: a new
    locator is only a candidate for distinctiveness, and a semantic judgment has not been made.

    Per-material identity signals (``identity_relation``):

    - ``unresolved_identity``: no designated primary identity (probe-only or undesignated).
    - ``known_primary_overlap``: every primary identity matches a prior selection (locator level).
    - ``partial_overlap``: some but not all primary identities match a prior selection.
    - ``unseen_primary_locator``: no primary identity matches a prior selection.

    Aggregate labels:

    - ``not_evaluated``: not an accepted ready seed, no prior ready selection was supplied, or
      the seed records no primary material.
    - ``ambiguous``: any material is unresolved, partial, or an unseen locator without a
      semantic distinction. A reused material in the same seed is still reported per material.
    - ``reused``: every primary material is a known primary overlap, with a qualifying
      alternative examined.
    - ``insufficient_alternatives_established``: every primary material is a known primary
      overlap and no qualifying alternative was recorded. Not a proof of scarcity.

    A qualifying alternative is a direction with a source identity outside the prior primary
    identities, a disposition of ``investigated`` or ``selected`` (not ``rejected``), and a
    recorded reason. An unseen URL alone is never an alternative.

    Labels are evaluation metadata. They never gate readiness.
    """
    supplied = list((supplied_history or {}).get("prior_campaigns") or [])
    prior_ready = [entry for entry in supplied if entry.get("status") == "ready"]
    prior_ids = [str(entry.get("campaign_id")) for entry in supplied]
    prior_identities: set[str] = set()
    for entry in prior_ready:
        for material in entry.get("materials") or []:
            prior_identities.update(material.get("identities") or [])
    base: dict[str, Any] = {
        "prior_campaign_ids_supplied": prior_ids,
        "materials": [],
        "qualifying_alternatives": 0,
    }
    if summary.get("outcome_status") != "ready":
        return {**base, "label": "not_evaluated",
                "rationale": "not an accepted ready seed; a nonready campaign is not a diversity "
                             "success"}
    if not prior_ready:
        return {**base, "label": "not_evaluated",
                "rationale": "no prior ready selection was supplied for this brief"}

    relations: list[dict[str, Any]] = []
    for material in summary.get("selected_primary_materials") or []:
        primary = list(material.get("identities") or [])
        overlap = [identity for identity in primary if identity in prior_identities]
        if not primary:
            relation = "unresolved_identity"
        elif not overlap:
            relation = "unseen_primary_locator"
        elif len(overlap) == len(primary):
            relation = "known_primary_overlap"
        else:
            relation = "partial_overlap"
        relations.append({
            "material_id": material.get("material_id"),
            "identity_relation": relation,
            "primary_source_identities": primary,
            "supporting_source_identities": list(material.get("supporting_identities") or []),
            "contribution_recorded": bool(str(material.get("intended_use") or "").strip()),
            "semantic_distinctiveness": "not_assessed",
        })
    alternatives = [
        item for item in summary.get("directions") or []
        if item.get("researcher_disposition") in ("investigated", "selected")
        and "reason" in item
        and any(
            identity not in prior_identities for identity in item.get("source_identities") or []
        )
    ]
    base["materials"] = relations
    base["qualifying_alternatives"] = len(alternatives)

    signals = {relation["identity_relation"] for relation in relations}
    if not relations:
        return {**base, "label": "not_evaluated",
                "rationale": "the accepted seed records no primary material; there is no primary "
                             "identity to compare"}
    if signals & {"unresolved_identity", "partial_overlap"}:
        label = "ambiguous"
        rationale = "a primary material has unresolved or partially overlapping identity"
    elif "unseen_primary_locator" in signals:
        label = "ambiguous"
        rationale = (
            "a primary locator is unseen in prior selections; it is a candidate for "
            "distinctiveness only, and no semantic case comparison has been recorded"
        )
    elif alternatives:
        label = "reused"
        rationale = (
            "every primary material reuses a prior locator at identity level; a qualifying "
            "alternative was recorded, but no distinct case has been established"
        )
    else:
        label = "insufficient_alternatives_established"
        rationale = (
            "every primary material reuses a prior locator and no qualifying alternative was "
            "recorded; this does not prove that alternatives are scarce"
        )
    return {**base, "label": label, "rationale": rationale}


def record_campaign_summary(
    result: dict[str, Any],
    *,
    catalog: CampaignCatalog,
    output_path: Path,
    verified: bool,
    supplied_history: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Record one campaign's summary, ready or nonready. Returns the recorded summary.

    The caller must run offline verification first and pass its outcome as ``verified``.
    ``supplied_history`` is the same-brief history this campaign received; it sets the
    diversity label. Returns None when the output lacks a campaign id or brief hash.
    """
    campaign_id, brief_sha256 = campaign_identity(result)
    if not campaign_id or not brief_sha256:
        return None
    summary = build_campaign_summary(result, catalog=catalog, verified=verified)
    summary["diversity"] = assess_diversity(summary, supplied_history=supplied_history)
    status = str(summary["outcome_status"])
    catalog.record_campaign_outcome(
        campaign_id=campaign_id,
        brief_sha256=brief_sha256,
        output_path=output_path,
        output_sha256=file_sha256(output_path),
        status=status,
        materials=summary.get("selected_primary_materials", []) if status == "ready" else [],
        summary=summary,
    )
    return summary


def _history_direction(item: dict[str, Any]) -> dict[str, Any]:
    """Direction as shown to later campaigns: no run, source or execution IDs.

    Historical IDs can never satisfy current evidence validation, so they are not carried into
    history at all. Source identities stay in the stored summary and are not repeated per lead.
    """
    entry: dict[str, Any] = {
        "direction": str(item.get("direction") or ""),
        "researcher_disposition": str(item.get("researcher_disposition") or ""),
    }
    if item.get("reason"):
        entry["reason"] = str(item["reason"])
    if item.get("final_seed_relation"):
        entry["final_seed_relation"] = str(item["final_seed_relation"])
    return entry


def _check_catalog_row(row: dict[str, Any]) -> str:
    """Cross-check one catalog row against its own summary. Returns a reason, or ""."""
    if row.get("status") not in OUTCOME_STATUSES:
        return "recorded status is not a known outcome"
    digest = hashlib.sha256(str(row.get("summary_json") or "").encode("utf-8")).hexdigest()
    if digest != row.get("summary_sha256"):
        return "recorded summary no longer matches its digest"
    summary = row.get("summary")
    if not isinstance(summary, dict):
        return "recorded summary is not a valid JSON object"
    if summary.get("schema") != SUMMARY_SCHEMA:
        return "recorded summary uses an unsupported or legacy version and is not migrated"
    if summary.get("campaign_id") != row.get("campaign_id") or (
        summary.get("brief_sha256") != row.get("brief_sha256")
    ):
        return "recorded summary identity does not match its catalog row"
    if summary.get("outcome_status") != row.get("status"):
        return "recorded status disagrees with its summary"
    expected = (
        summary.get("selected_primary_materials") or [] if row.get("status") == "ready" else []
    )
    if _canonical_json(row.get("materials")) != _canonical_json(expected):
        return "redundant materials column disagrees with the summary"
    return ""


def _check_saved_output(row: dict[str, Any]) -> str:
    """Re-hash the saved output and confirm its identity. Returns a reason, or ""."""
    path = Path(str(row.get("output_path") or ""))
    try:
        digest = file_sha256(path)
    except OSError:
        digest = ""
    if digest != row.get("output_sha256"):
        return "saved output is missing or changed since it was recorded"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "saved output is not valid JSON"
    if not isinstance(saved, dict):
        return "saved output is not a JSON object"
    campaign_id, brief_sha256 = campaign_identity(saved)
    if campaign_id != row.get("campaign_id") or brief_sha256 != row.get("brief_sha256"):
        return "saved output identity does not match its catalog row"
    return ""


def _history_entry(row: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    ready = row["status"] == "ready"
    return {
        "campaign_id": row["campaign_id"],
        "status": row["status"],
        "summary_sha256": row["summary_sha256"],
        "materials": summary.get("selected_primary_materials", []) if ready else [],
        "directions": [
            _history_direction(item)
            for item in (summary.get("directions") or [])
            if isinstance(item, dict)
        ],
        "observations": [
            {"text": str(item.get("established") or "")}
            for item in (summary.get("investigations") or [])
            if isinstance(item, dict) and item.get("established")
        ],
    }


def snapshot_digest(prior: list[dict[str, Any]]) -> str:
    """Digest of the eligible campaign set and each campaign's recorded summary digest."""
    pairs = [[entry["campaign_id"], entry.get("summary_sha256", "")] for entry in prior]
    return hashlib.sha256(_canonical_json(pairs).encode("utf-8")).hexdigest()


def build_same_brief_history(
    catalog: CampaignCatalog, *, brief_sha256: str, exclude_campaign_id: str
) -> dict[str, Any]:
    """Eligible same-brief history at one snapshot, excluding the current campaign.

    Every eligible campaign is kept: there is no recent-N cutoff for the comparison. A row is
    eligible only if its summary and its saved output both pass their integrity checks. Any
    failure is reported in ``rejected`` with a reason and never affects other rows. The
    ``comparison`` block records the scope actually compared, so the same object can seed both
    the kickoff context and the end-of-campaign diversity report.
    """
    prior: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for row in catalog.list_campaign_outcomes(
        brief_sha256, exclude_campaign_id=exclude_campaign_id
    ):
        try:
            reason = _check_catalog_row(row) or _check_saved_output(row)
        except (KeyError, TypeError, ValueError, AttributeError):
            reason = "catalog row is malformed"
        if reason:
            rejected.append({"campaign_id": str(row.get("campaign_id") or ""), "reason": reason})
            continue
        prior.append(_history_entry(row, row["summary"]))
    return {
        "schema": HISTORY_SCHEMA,
        "brief_sha256": brief_sha256,
        "prior_campaigns": prior,
        "rejected": rejected,
        "comparison": {
            "campaign_count": len(prior),
            "ready_count": sum(1 for entry in prior if entry.get("status") == "ready"),
            "campaign_ids": [entry["campaign_id"] for entry in prior],
            "snapshot_sha256": snapshot_digest(prior),
        },
    }


def _direction_group_key(
    entry: dict[str, Any], *, campaign_id: Any, ordinal: int
) -> tuple[Any, ...]:
    """Grouping key for consolidation. Only exact, conservatively equivalent records merge.

    The key keeps candidate identity, disposition, reason (missing and explicit reasons stay
    distinct) and final-seed relation. A source-free direction is scoped to its campaign and
    position, so unknown candidates are never merged together just because they lack identity.
    """
    identities = tuple(sorted(entry.get("source_identities") or []))
    text = " ".join(str(entry.get("direction") or "").lower().split())
    reason = (
        " ".join(str(entry["reason"]).split()) if entry.get("reason") else None
    )
    scope: tuple[Any, ...] = () if identities else (campaign_id, ordinal)
    return (
        text,
        identities,
        entry.get("researcher_disposition"),
        reason,
        entry.get("final_seed_relation"),
        scope,
    )


def consolidate_directions(prior: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group explored directions across campaigns without newest-wins.

    Each group keeps its first-seen wording, every distinct disposition, reason and final-seed
    relation (they are part of the key), and provenance: occurrence count, first and last
    contributing campaign, and the campaigns involved. Counts are research-activity signals,
    never votes. Ordering follows the oldest-first campaign order, so output is deterministic.
    """
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for entry in prior:
        campaign_id = entry.get("campaign_id")
        for ordinal, item in enumerate(entry.get("directions") or []):
            if not isinstance(item, dict) or not str(item.get("direction") or "").strip():
                continue
            key = _direction_group_key(item, campaign_id=campaign_id, ordinal=ordinal)
            group = groups.get(key)
            if group is None:
                group = {
                    "direction": str(item.get("direction") or ""),
                    "source_identities": list(item.get("source_identities") or []),
                    "researcher_disposition": item.get("researcher_disposition"),
                    "final_seed_relation": item.get("final_seed_relation"),
                    "occurrences": 0,
                    "campaign_ids": [],
                    "statuses": [],
                }
                if item.get("reason"):
                    group["reason"] = str(item["reason"])
                groups[key] = group
            group["occurrences"] += 1
            if campaign_id not in group["campaign_ids"]:
                group["campaign_ids"].append(campaign_id)
            status = entry.get("status")
            if status and status not in group["statuses"]:
                group["statuses"].append(status)
    return list(groups.values())


def build_cumulative_view(prior: list[dict[str, Any]]) -> dict[str, Any]:
    """Host-only comparison over every eligible campaign at this snapshot.

    Identities come from ready campaigns only and are kept complete, with the campaigns that
    selected each one. Directions are consolidated without a cap. Prompt bounds are applied
    separately by ``format_same_brief_history``.
    """
    identities: dict[str, dict[str, Any]] = {}
    for entry in prior:
        if entry.get("status") != "ready":
            continue
        for material in entry.get("materials") or []:
            for identity in material.get("identities") or []:
                record = identities.setdefault(
                    identity, {"identity": identity, "campaign_ids": [], "material_ids": []}
                )
                if entry["campaign_id"] not in record["campaign_ids"]:
                    record["campaign_ids"].append(entry["campaign_id"])
                material_id = material.get("material_id")
                if material_id and material_id not in record["material_ids"]:
                    record["material_ids"].append(material_id)
    return {
        "selected_identities": list(identities.values()),
        "explored_directions": consolidate_directions(prior),
    }


PROMPT_AGGREGATE_SCOPE = "all eligible same-brief summaries"
_NONE_TEXT = (
    "SAME-BRIEF HISTORY: none. No prior campaign exists for this exact brief, so no "
    "primary selections or directions are recorded."
)
# Per-section character budgets. They sum below MAX_HISTORY_TEXT_CHARS with the header, so no
# section can starve another, and the text never cuts through a line.
_SECTION_BUDGETS: dict[str, int] = {
    "detail": 1_100,
    "identities": 1_200,
    "directions": 2_000,
    "nonready": 300,
    "observations": 800,
}
_OMISSION_RESERVE = 130


class _Section:
    """Lines of one prompt section, added whole or omitted with a counted note."""

    def __init__(self, key: str, title: str) -> None:
        self.key = key
        self.title = title
        self.budget = _SECTION_BUDGETS[key]
        self.lines: list[str] = []
        self.used = len(title) + 1
        self.omitted = 0
        self.campaign_ids: list[str] = []

    def add(self, line: str, campaigns: tuple[Any, ...] = ()) -> bool:
        if self.used + len(line) + 1 + _OMISSION_RESERVE > self.budget:
            self.omitted += 1
            return False
        self.lines.append(line)
        self.used += len(line) + 1
        for campaign_id in campaigns:
            if campaign_id is not None and str(campaign_id) not in self.campaign_ids:
                self.campaign_ids.append(str(campaign_id))
        return True

    def render(self) -> str:
        if not self.lines:
            return ""
        out = [self.title, *self.lines]
        if self.omitted:
            out.append(
                f"(+{self.omitted} more not shown here; the cumulative comparison covers every "
                "eligible campaign, and only these lines are shown)"
            )
        return "\n".join(out)


def render_same_brief_history(
    history: dict[str, Any] | None,
    *,
    blocked: Sequence[str] = (),
) -> dict[str, Any]:
    """Model-facing history with deterministic section budgets and exposure accounting.

    Ready campaigns contribute verified primary selections. Every campaign contributes its
    researcher directions as leads; nonready campaigns are labelled as establishing nothing.
    Sections are added whole or omitted with a counted note, never cut mid-line. The returned
    metadata records which campaigns actually appear in the text, separately from the aggregate
    scope (all eligible campaigns), so exposure is not overstated.

    ``blocked`` lists source-policy substrings (the same contract as the run's ``blocked``
    list). A prompt-visible lead whose text or identity matches is omitted and counted as a
    policy omission. Policy denial is not evidence of technical unsuitability, so the prompt
    says so. The comparison view is not filtered: policy governs what is shown, not what is
    counted. Production campaigns pass no list today; see docs/usage.md.
    """
    policy = _PolicyFilter(blocked)
    prior = list((history or {}).get("prior_campaigns") or [])
    comparison = dict((history or {}).get("comparison") or {})
    snapshot = {
        "comparison_campaign_count": int(comparison.get("campaign_count", len(prior))),
        "comparison_ready_count": int(
            comparison.get("ready_count", sum(1 for e in prior if e.get("status") == "ready"))
        ),
        "comparison_snapshot_sha256": str(
            comparison.get("snapshot_sha256") or snapshot_digest(prior)
        ),
        "prompt_aggregate_scope": PROMPT_AGGREGATE_SCOPE,
    }
    if not prior:
        return _rendered(_NONE_TEXT, snapshot, detail_ids=[], contributors=[], omitted={},
                         eligible=0)

    ready = [entry for entry in prior if entry.get("status") == "ready"]
    nonready = [entry for entry in prior if entry.get("status") != "ready"]
    header = "\n".join([
        "SAME-BRIEF HISTORY (navigation guidance only; not evidence; no citable IDs here).",
        f"Prior campaigns for this exact brief: {len(prior)} "
        f"({len(ready)} verified ready, {len(nonready)} nonready).",
        "" if ready else "No verified prior selections: no earlier campaign is ready.",
    ]).rstrip()

    detail = _Section("detail", (
        "Earlier selected primary materials from verified ready campaigns (seek complementary "
        "alternatives where the brief allows; re-establish anything you use under this "
        "campaign's own rules):"
    ))
    detail_ids: list[str] = []
    for entry in ready[-MAX_DETAILED_CAMPAIGNS:]:
        campaign_id = entry.get("campaign_id")
        shown_any = False
        for material in entry.get("materials") or []:
            material_ids = [str(i) for i in material.get("identities") or []]
            if not policy.allowed(material.get("description"), *material_ids):
                continue
            identities = ", ".join(material_ids) or "no source identity"
            line = (
                f"    {material.get('material_id')} (campaign {campaign_id}): "
                f"{_clip(material.get('description'), MAX_DESCRIPTION_CHARS)} [{identities}]"
            )
            if detail.add(line, campaigns=(campaign_id,)):
                shown_any = True
        if shown_any and campaign_id not in detail_ids:
            detail_ids.append(str(campaign_id))

    view = build_cumulative_view(prior)
    identities = _Section(
        "identities",
        "Already-selected source identities (deprioritize, do not treat as established):",
    )
    for record in view["selected_identities"][:MAX_AGGREGATE_IDENTITIES]:
        if not policy.allowed(record["identity"]):
            continue
        identities.add(
            f"- {record['identity']} (selected in {len(record['campaign_ids'])} campaign(s))",
            campaigns=record["campaign_ids"],
        )

    directions = _Section("directions", (
        "Explored directions (leads only; the disposition is what that earlier researcher "
        "recorded; no reason means none was recorded):"
    ))
    for item in view["explored_directions"][:MAX_AGGREGATE_DIRECTIONS]:
        if not policy.allowed(item.get("direction"), item.get("reason")):
            continue
        ids = [str(cid) for cid in item.get("campaign_ids") or []]
        where = ", ".join(ids[:3]) + (f", +{len(ids) - 3} more" if len(ids) > 3 else "")
        line = (
            f"- [{where}; {item.get('occurrences')} occurrence(s)] "
            f"{_clip(item.get('direction'), MAX_DESCRIPTION_CHARS)}"
            f" | disposition: {item.get('researcher_disposition')}"
        )
        if item.get("reason"):
            line += f" | reason: {_clip(item['reason'], MAX_RATIONALE_CHARS)}"
        if item.get("final_seed_relation"):
            line += f" | earlier final seed: {item['final_seed_relation']}"
        directions.add(line, campaigns=ids)

    nonready_section = _Section("nonready", (
        "Nonready earlier campaigns (incomplete or failed; they established no accepted "
        "selection; use their leads only with fresh verification):"
    ))
    for entry in nonready:
        nonready_section.add(
            f"- {entry.get('campaign_id')} ({entry.get('status')})",
            campaigns=(entry.get("campaign_id"),),
        )

    observations_section = _Section("observations", (
        "Earlier observations (historical leads, not evidence):"
    ))
    observation_rows = [
        (entry.get("campaign_id"), item.get("text"))
        for entry in prior
        for item in (entry.get("observations") or [])
        if isinstance(item, dict) and item.get("text")
    ]
    for campaign_id, text in observation_rows[-MAX_OBSERVATION_LINES:]:
        if not policy.allowed(text):
            continue
        observations_section.add(
            f"- [{campaign_id}] {_clip(text, MAX_OBSERVATION_CHARS)}", campaigns=(campaign_id,)
        )

    sections = [detail, identities, directions, nonready_section, observations_section]
    body = [section.render() for section in sections]
    policy_line = ""
    if policy.omitted:
        policy_line = (
            f"Leads omitted by source policy: {policy.omitted}. A policy omission says nothing "
            "about technical suitability."
        )
    text = "\n".join(part for part in [header, policy_line, *body] if part)
    if len(text) > MAX_HISTORY_TEXT_CHARS:  # Defensive: budgets are sized to prevent this.
        text = "\n".join(text.splitlines()[:-1])
    contributors: list[str] = []
    for section in sections:
        for campaign_id in section.campaign_ids:
            if campaign_id not in contributors:
                contributors.append(campaign_id)
    omitted = {section.key: section.omitted for section in sections if section.omitted}
    return _rendered(text, snapshot, detail_ids=detail_ids, contributors=contributors,
                     omitted=omitted, eligible=len(prior), policy_omitted=policy.omitted)


class _PolicyFilter:
    """Prompt-only source-policy screen for history leads (spec section 9.4)."""

    def __init__(self, blocked: Sequence[str]) -> None:
        self._blocked = [str(part) for part in blocked if str(part)]
        self.omitted = 0

    def allowed(self, *texts: object) -> bool:
        if not self._blocked:
            return True
        if any(is_blocked(str(text), self._blocked) for text in texts if text):
            self.omitted += 1
            return False
        return True


def _rendered(
    text: str,
    snapshot: dict[str, Any],
    *,
    detail_ids: list[str],
    contributors: list[str],
    omitted: dict[str, int],
    eligible: int,
    policy_omitted: int = 0,
) -> dict[str, Any]:
    return {
        "text": text,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        **snapshot,
        "prompt_detail_campaign_ids": detail_ids,
        "prompt_contributing_campaign_ids": contributors,
        "omitted_detail_count": max(0, eligible - len(detail_ids)),
        "omitted_by_section": omitted,
        "prompt_policy_omitted_count": policy_omitted,
    }


def format_same_brief_history(history: dict[str, Any] | None) -> str:
    """Prompt text only. See ``render_same_brief_history`` for exposure metadata."""
    return str(render_same_brief_history(history)["text"])
