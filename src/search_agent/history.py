"""Same-brief campaign summaries and history (V5.1 Section 13.2 and follow-up Section 2).

History is navigation guidance for repeated runs of one exact planner brief. It is keyed by the
canonical full brief hash. Every campaign that finishes with an output file leaves a compact
summary here: researcher directions with their dispositions, observations, and, for verified
``ready`` campaigns only, the selected primary materials and what they contributed. Nonready
campaigns are kept as nonready. Their directions and observations can guide later exploration,
but they never establish a prior accepted selection.

History is never evidence. The current campaign must re-establish every claim it uses under its
own source and probe rules, and history never supplies citable source or execution IDs.

Storage reuses the existing campaign catalog (``campaign_outcomes``). A recorded summary is only
trusted while the saved campaign output still hashes to the digest stored at recording time.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .campaign import CampaignCatalog
from .directions import normalize_directions

HISTORY_SCHEMA = "same-brief-history.v2"
SUMMARY_SCHEMA = "campaign-summary.v1"
MAX_PRIOR_CAMPAIGNS = 8
MAX_MATERIALS_PER_CAMPAIGN = 8
MAX_IDENTITIES_PER_MATERIAL = 4
MAX_CONTRIBUTIONS_PER_MATERIAL = 6
MAX_DESCRIPTION_CHARS = 200
MAX_DIRECTIONS_PER_CAMPAIGN = 16
MAX_OBSERVATIONS_PER_CAMPAIGN = 6
MAX_OBSERVATION_CHARS = 300
MAX_RATIONALE_CHARS = 400
MAX_AGGREGATE_IDENTITIES = 24
MAX_AGGREGATE_DIRECTIONS = 24
MAX_DETAILED_CAMPAIGNS = 4
MAX_OBSERVATION_LINES = 8
MAX_HISTORY_TEXT_CHARS = 6_000
OUTCOME_STATUSES = ("ready", "incomplete", "failed")

_TRACKING_PARAM = re.compile(r"^(utm_.*|fbclid|gclid|ref|ref_src)$", re.IGNORECASE)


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


def _material_identities(
    material: dict[str, Any],
    evidence: list[Any],
    catalog: CampaignCatalog,
    campaign_id: str,
) -> list[str]:
    identities: list[str] = []
    for index in material.get("evidence_indices") or []:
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


def _contributions(material: dict[str, Any], artifacts: list[Any]) -> dict[str, Any]:
    """What a material contributes to the blueprint: its intended use and the artifacts it feeds."""
    material_id = material.get("material_id")
    uses = [
        {
            "artifact_id": str(item.get("artifact_id") or ""),
            "description": _clip(item.get("description"), MAX_DESCRIPTION_CHARS),
        }
        for item in artifacts
        if isinstance(item, dict) and item.get("material_id") == material_id
    ]
    return {
        "intended_use": _clip(material.get("intended_use"), MAX_DESCRIPTION_CHARS),
        "artifacts": uses[:MAX_CONTRIBUTIONS_PER_MATERIAL],
    }


def primary_material_summary(
    seed: dict[str, Any], catalog: CampaignCatalog, campaign_id: str
) -> list[dict[str, Any]]:
    """Primary materials of one saved seed, with canonical source identities and contributions.

    A primary material is one whose ``research_role`` is ``primary``. Its identities come from
    the origin URLs of the registered sources that its evidence rows cite. A probe-only primary
    material has an empty identity list; it still appears by description.
    """
    evidence = seed.get("evidence") or []
    artifacts = seed.get("artifacts") or []
    summary: list[dict[str, Any]] = []
    for material in seed.get("materials") or []:
        if not isinstance(material, dict) or material.get("research_role") != "primary":
            continue
        identities = _material_identities(material, evidence, catalog, campaign_id)
        summary.append(
            {
                "material_id": str(material.get("material_id") or ""),
                "description": _clip(material.get("description"), MAX_DESCRIPTION_CHARS),
                "identities": identities[:MAX_IDENTITIES_PER_MATERIAL],
                **_contributions(material, artifacts),
            }
        )
        if len(summary) >= MAX_MATERIALS_PER_CAMPAIGN:
            break
    return summary


def _seed_identity_roles(
    seed: dict[str, Any], catalog: CampaignCatalog, campaign_id: str
) -> dict[str, set[str]]:
    """Map each source identity cited by the seed to the research roles it plays there."""
    evidence = seed.get("evidence") or []
    roles: dict[str, set[str]] = {}
    for material in seed.get("materials") or []:
        if not isinstance(material, dict):
            continue
        role = str(material.get("research_role") or "unspecified")
        for identity in _material_identities(material, evidence, catalog, campaign_id):
            roles.setdefault(identity, set()).add(role)
    return roles


def _final_seed_relation(
    identities: list[str], roles: dict[str, set[str]], accepted: bool
) -> str:
    """How a researcher direction relates to the accepted seed.

    Absence from the final seed is reported as ``not_in_final_seed`` only as a fact. It is never
    read as a rejection. A direction with no resolvable source identity stays ``unknown``.
    """
    if not accepted:
        return "no_accepted_seed"
    if not identities:
        return "unknown"
    merged: set[str] = set()
    for identity in identities:
        merged |= roles.get(identity, set())
    if "primary" in merged:
        return "primary"
    if merged:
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
            if len(entries) >= MAX_DIRECTIONS_PER_CAMPAIGN:
                return entries
    return entries


def _observations(result: dict[str, Any]) -> list[dict[str, str]]:
    observations: list[dict[str, str]] = []
    for envelope in _envelopes(result):
        summary = envelope.get("investigation_summary")
        if not isinstance(summary, dict):
            continue
        text = _clip(summary.get("established"), MAX_OBSERVATION_CHARS)
        if text:
            observations.append({"run_id": str(envelope.get("run_id") or ""), "text": text})
        if len(observations) >= MAX_OBSERVATIONS_PER_CAMPAIGN:
            break
    return observations


def build_campaign_summary(
    result: dict[str, Any], *, catalog: CampaignCatalog, verified: bool
) -> dict[str, Any]:
    """Compact, bounded summary of one campaign, built only from its saved records.

    Uses the finished seed, the per-run envelopes in ``progress``, and catalog source identities.
    No model call. Missing rejection reasons stay missing; nothing is inferred.
    """
    seed = _seed_of(result)
    campaign_id, brief_sha256 = campaign_identity(result)
    status = campaign_outcome_status(result, verified=verified)
    accepted = status == "ready"
    roles = _seed_identity_roles(seed, catalog, campaign_id)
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
        "directions": directions,
        "rejected_alternatives": [
            entry
            for entry in directions
            if entry["researcher_disposition"] == "rejected" and "reason" in entry
        ],
        "observations": _observations(result),
    }
    materials = primary_material_summary(seed, catalog, campaign_id)
    if accepted:
        summary["selected_primary_materials"] = materials
        rationale = _clip(seed.get("rationale"), MAX_RATIONALE_CHARS)
        if rationale:
            summary["decision_rationale"] = rationale
    else:
        # Draft material choices from a nonready campaign are shown as candidates only.
        summary["draft_candidates"] = materials
    return summary


def assess_diversity(
    summary: dict[str, Any], *, supplied_history: dict[str, Any] | None
) -> dict[str, Any]:
    """Evaluation label for repeated-input diversity (V5.1 Section 13.4), outside the seed.

    Compares this campaign's selected primary identities with the prior ready selections that
    were actually supplied to it. Labels:

    - ``distinct``: a primary material resolves to an identity no prior ready selection used,
      and it has a linked artifact (its concrete contribution).
    - ``ambiguous``: no such distinct material, but a primary material has no resolvable identity
      or a new identity has no linked contribution.
    - ``reused``: every primary material overlaps prior selections, and at least one investigated
      alternative exists that was not selected.
    - ``insufficient_alternatives_established``: every primary material overlaps prior selections
      and no alternative identity was established in this campaign.
    - ``not_evaluated``: not an accepted ready seed, or no prior ready selections were supplied.

    Labels are evaluation metadata. They never gate readiness, and a model's claim of exhaustion
    is not a label input.
    """
    supplied = list((supplied_history or {}).get("prior_campaigns") or [])
    prior_ready = [entry for entry in supplied if entry.get("status") == "ready"]
    prior_ids = [str(entry.get("campaign_id")) for entry in supplied]
    prior_identities: set[str] = set()
    for entry in prior_ready:
        for material in entry.get("materials") or []:
            prior_identities.update(material.get("identities") or [])
    base: dict[str, Any] = {"prior_campaign_ids_supplied": prior_ids, "materials": []}
    if summary.get("outcome_status") != "ready":
        return {**base, "label": "not_evaluated",
                "rationale": "not an accepted ready seed; a nonready campaign is not a diversity "
                             "success"}
    if not prior_ready:
        return {**base, "label": "not_evaluated",
                "rationale": "no prior ready selection was supplied for this brief"}

    relations: list[dict[str, Any]] = []
    for material in summary.get("selected_primary_materials") or []:
        identities = list(material.get("identities") or [])
        if not identities:
            relation = "unresolved"
        elif prior_identities.intersection(identities):
            relation = "reused"
        else:
            relation = "new"
        relations.append({
            "material_id": material.get("material_id"),
            "relation": relation,
            "identities": identities,
            "linked_artifacts": len(material.get("artifacts") or []),
        })
    base["materials"] = relations

    distinct = [
        r for r in relations if r["relation"] == "new" and r["linked_artifacts"] > 0
    ]
    if distinct:
        label = "distinct"
        rationale = "a primary material with a new source identity has a linked artifact"
    elif any(r["relation"] == "unresolved" for r in relations):
        label = "ambiguous"
        rationale = "a primary material has no resolvable source identity"
    elif any(r["relation"] == "new" for r in relations):
        label = "ambiguous"
        rationale = "a new primary identity has no linked artifact, so its contribution is unclear"
    else:
        alternatives = [
            d for d in summary.get("directions") or []
            if [i for i in d.get("source_identities") or [] if i not in prior_identities]
        ]
        if alternatives:
            label = "reused"
            rationale = "all primary materials reuse prior selections; alternatives were examined"
        else:
            label = "insufficient_alternatives_established"
            rationale = "all primary materials reuse prior selections and no alternative identity "
            rationale += "was established in this campaign"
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


def build_same_brief_history(
    catalog: CampaignCatalog, *, brief_sha256: str, exclude_campaign_id: str
) -> dict[str, Any]:
    """Bounded history for this exact brief hash, excluding the current campaign.

    Recorded summaries whose saved output is missing or no longer matches its recorded digest
    are rejected, not used. Nonready entries carry no selected materials.
    """
    prior: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for row in catalog.list_campaign_outcomes(
        brief_sha256, exclude_campaign_id=exclude_campaign_id
    ):
        try:
            digest = file_sha256(Path(row["output_path"]))
        except OSError:
            digest = ""
        if digest != row["output_sha256"]:
            rejected.append(
                {
                    "campaign_id": row["campaign_id"],
                    "reason": "saved output is missing or changed since it was recorded",
                }
            )
            continue
        summary_digest = hashlib.sha256(str(row.get("summary_json") or "").encode("utf-8"))
        if summary_digest.hexdigest() != row.get("summary_sha256"):
            rejected.append(
                {
                    "campaign_id": row["campaign_id"],
                    "reason": "recorded summary no longer matches its digest",
                }
            )
            continue
        summary = row.get("summary") if isinstance(row.get("summary"), dict) else {}
        ready = row.get("status") == "ready"
        prior.append(
            {
                "campaign_id": row["campaign_id"],
                "status": row["status"],
                "materials": row["materials"] if ready else [],
                "directions": [
                    _history_direction(item)
                    for item in (summary.get("directions") or [])
                    if isinstance(item, dict)
                ],
                "observations": [
                    {"text": str(item.get("text") or "")}
                    for item in (summary.get("observations") or [])
                    if isinstance(item, dict) and item.get("text")
                ],
            }
        )
    return {
        "schema": HISTORY_SCHEMA,
        "brief_sha256": brief_sha256,
        "prior_campaigns": prior[-MAX_PRIOR_CAMPAIGNS:],
        "rejected": rejected,
    }


def _aggregate_history(prior: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Deduplicated selections and explored directions across the retained campaigns.

    Identities come from ready campaigns only. Directions come from every campaign, keeping the
    most recent occurrence of each direction text, so repeated leads are shown once.
    """
    identities: list[str] = []
    for entry in prior:
        if entry.get("status") != "ready":
            continue
        for material in entry.get("materials") or []:
            for identity in material.get("identities") or []:
                if identity not in identities:
                    identities.append(identity)
    directions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in reversed(prior):
        for item in entry.get("directions") or []:
            key = " ".join(str(item.get("direction") or "").lower().split())
            if not key or key in seen:
                continue
            seen.add(key)
            directions.append(
                {
                    "campaign_id": entry.get("campaign_id"),
                    "status": entry.get("status"),
                    **item,
                }
            )
    directions.reverse()
    return {
        "selected_identities": identities[:MAX_AGGREGATE_IDENTITIES],
        "explored_directions": directions[:MAX_AGGREGATE_DIRECTIONS],
    }


def format_same_brief_history(history: dict[str, Any] | None) -> str:
    """Host-owned prompt text. Labels it as navigation guidance, not evidence.

    Ready campaigns contribute verified primary selections. Every campaign contributes its
    researcher directions as leads; nonready campaigns are labelled as establishing nothing.
    """
    prior = list((history or {}).get("prior_campaigns") or [])
    if not prior:
        return (
            "SAME-BRIEF HISTORY: none. No prior campaign exists for this exact brief, so no "
            "primary selections or directions are recorded."
        )
    ready = [entry for entry in prior if entry.get("status") == "ready"]
    nonready = [entry for entry in prior if entry.get("status") != "ready"]
    lines = [
        "SAME-BRIEF HISTORY (navigation guidance only; not evidence; no citable IDs here).",
        f"Prior campaigns for this exact brief: {len(prior)} "
        f"({len(ready)} verified ready, {len(nonready)} nonready).",
    ]
    if ready:
        lines.append(
            "Earlier selected primary materials from verified ready campaigns (seek complementary "
            "alternatives where the brief allows; re-establish anything you use under this "
            "campaign's own rules):"
        )
        for entry in ready[-MAX_DETAILED_CAMPAIGNS:]:
            lines.append(f"- campaign {entry.get('campaign_id')}:")
            for material in entry.get("materials") or []:
                identities = ", ".join(material.get("identities") or []) or "no source identity"
                lines.append(
                    f"    {material.get('material_id')}: {material.get('description')} "
                    f"[{identities}]"
                )
    else:
        lines.append("No verified prior selections: no earlier campaign is ready.")
    aggregate = _aggregate_history(prior)
    if aggregate["selected_identities"]:
        lines.append(
            "Already-selected source identities (deprioritize, do not treat as established): "
            + "; ".join(aggregate["selected_identities"])
        )
    if aggregate["explored_directions"]:
        lines.append(
            "Explored directions (leads only; the disposition is what that earlier researcher "
            "recorded; no reason means none was recorded):"
        )
        for item in aggregate["explored_directions"]:
            detail = f"- [{item.get('campaign_id')}, {item.get('status')}] {item.get('direction')}"
            detail += f" | disposition: {item.get('researcher_disposition')}"
            if item.get("reason"):
                detail += f" | reason: {item['reason']}"
            relation = item.get("final_seed_relation")
            if relation:
                detail += f" | earlier final seed: {relation}"
            lines.append(detail)
    if nonready:
        lines.append(
            "Nonready earlier campaigns (incomplete or failed; they established no accepted "
            "selection; use their leads only with fresh verification): "
            + "; ".join(f"{e.get('campaign_id')} ({e.get('status')})" for e in nonready)
        )
    observations = [
        f"[{entry.get('campaign_id')}] {item.get('text')}"
        for entry in prior
        for item in (entry.get("observations") or [])
        if isinstance(item, dict) and item.get("text")
    ]
    if observations:
        lines.append("Earlier observations (historical leads, not evidence):")
        lines.extend(f"- {text}" for text in observations[-MAX_OBSERVATION_LINES:])
    text = "\n".join(lines)
    if len(text) > MAX_HISTORY_TEXT_CHARS:
        text = text[: MAX_HISTORY_TEXT_CHARS - 1].rstrip() + "…"
    return text
