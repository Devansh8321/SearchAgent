"""V5.1 host orchestration: real conduct_research + catalog search callbacks."""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .agent import ResearchError, research
from .campaign import CampaignCatalog
from .embeddings import Embedder
from .evidence_retrieval import EvidenceRetrievalMode, resolve_evidence_retrieval
from .outcome import build_run_outcome
from .planner import canonical_brief_sha256, validate_planner_brief
from .probes import ExecutionError
from .run_meta import CANONICAL_CONTRACT_VERSION, new_run_id
from .sandbox import DEFAULT_IMAGE, Sandbox
from .sources import SourceError, normalize_blocked

_log = logging.getLogger(__name__)

ConductResearch = Callable[[str], dict[str, Any]]
SearchEvidenceFn = Callable[[str, int], list[dict[str, Any]]]
GetResearchRecordFn = Callable[..., dict[str, Any]]
ListResearchRecordsFn = Callable[..., dict[str, Any]]

BRIEF_DISPLAY_CHARS = 250
SUMMARY_DISPLAY_CHARS = 500
HISTORY_BLOCK_CHARS = 6_000


def format_campaign_context(
    *,
    attempts_used: int,
    attempts_max: int,
    prior_envelopes: list[dict[str, Any]] | None = None,
    source_inventory_text: str | None = None,
    library_attached: bool = True,
    same_brief_history_text: str | None = None,
) -> str:
    """Build the host-owned campaign context block (excludes charter and new brief)."""
    prior_envelopes = list(prior_envelopes or [])
    attempt_no = attempts_used + 1
    lines = [
        f"Research attempt {attempt_no}/{attempts_max}; "
        f"runs_used={attempts_used}; "
        f"runs_remaining={max(0, attempts_max - attempts_used)} "
        f"(including this attempt)"
    ]
    if not prior_envelopes:
        lines.append("Previous investigations: none yet in this campaign.")
    else:
        lines.append("Previous investigations:")
        for env in prior_envelopes:
            run_id = str(env.get("run_id") or "?")
            status = str(env.get("status") or "?")
            brief = _truncate(str(env.get("brief") or ""), BRIEF_DISPLAY_CHARS)
            lines.append(f"  [{run_id}, {status}] {brief}")
            if status == "completed":
                summary = env.get("investigation_summary")
                if isinstance(summary, dict):
                    examined = summary.get("examined") or []
                    if examined:
                        exam = "; ".join(str(x) for x in examined[:4])
                        lines.append(f"    Examined: {_truncate(exam, SUMMARY_DISPLAY_CHARS)}")
                    established = str(summary.get("established") or "").strip()
                    if established:
                        lines.append(
                            f"    Established: {_truncate(established, SUMMARY_DISPLAY_CHARS)}"
                        )
                    limitations = str(summary.get("limitations") or "").strip()
                    if limitations:
                        lines.append(
                            f"    Limitations: {_truncate(limitations, SUMMARY_DISPLAY_CHARS)}"
                        )
                else:
                    lines.append("    Outcome: completed (no investigation_summary on record).")
                probes = env.get("local_probes") or []
                if probes:
                    lines.append(f"    Accepted local probes: {len(probes)}")
            else:
                err = env.get("error") or {}
                kind = err.get("kind") if isinstance(err, dict) else None
                msg = err.get("message") if isinstance(err, dict) else None
                detail = f"{kind}: {msg}" if kind or msg else str(env.get("status"))
                lines.append(f"    Outcome: {_truncate(detail, SUMMARY_DISPLAY_CHARS)}")
                if library_attached:
                    lines.append(
                        "    Eligible saved sources may remain available via search_evidence."
                    )
                else:
                    lines.append(
                        "    Attachment failed; do not assume prior sources are searchable."
                    )
            exec_total = int(
                env.get("executions_total") or len(env.get("executions_recorded") or [])
            )
            if exec_total:
                lines.append(f"    Recorded sandbox executions: {exec_total}")
    if source_inventory_text:
        lines.append(source_inventory_text.rstrip())
    elif prior_envelopes and library_attached:
        lines.append(
            "Searchable historical library: titles not yet available for this campaign; "
            "use search_evidence(query) when prior passages may help."
        )
    elif prior_envelopes and not library_attached:
        lines.append(
            "Searchable historical library: unavailable (attachment did not succeed)."
        )
    else:
        lines.append("Searchable historical library: empty (first attempt).")
    lines.append(
        "Titles and previous summaries are not citable evidence. Use "
        "search_evidence(query) to retrieve and register relevant passages."
    )
    text = "\n".join(lines)
    if len(text) > HISTORY_BLOCK_CHARS:
        omitted = len(text) - HISTORY_BLOCK_CHARS
        text = text[:HISTORY_BLOCK_CHARS] + f"\n… truncated ({omitted} chars omitted)"
    # The same-brief block has its own bound (format_same_brief_history). It is appended after
    # the campaign budget so a long run summary cannot truncate the cross-campaign guidance.
    if same_brief_history_text:
        text = text + "\n" + same_brief_history_text.rstrip()
    return text


def _truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def make_conduct_research(
    *,
    campaign_id: str,
    campaigns_dir: Path,
    runs_dir: Path,
    model: str,
    client: Any,
    research_kwargs: dict[str, Any] | None = None,
    use_sandbox: bool = False,
    sandbox_image: str = DEFAULT_IMAGE,
    planner_brief: dict[str, Any],
) -> ConductResearch:
    """Build an awaited conduct_research callback for ``run_supervisor``.

    Host fixes campaign identity and directories. The supervisor supplies only ``brief``.
    Budget counters are applied by ``run_supervisor`` after this returns — do not add them here.

    When ``use_sandbox`` is true, each research run gets its own Docker sandbox under
    ``<run_out>/workspace`` (bash + read_sandbox_file), torn down when that run ends.

    Call ``conduct.set_kickoff_context(...)`` before each invocation so attempt
    counters and prior envelopes come from supervisor state (authoritative). The context
    may carry ``planner_brief_sha256``; a mismatch with the frozen brief fails the run.
    """
    campaigns_dir = Path(campaigns_dir)
    runs_dir = Path(runs_dir)
    frozen_brief = validate_planner_brief(planner_brief)
    frozen_sha256 = canonical_brief_sha256(frozen_brief)
    target_env = frozen_brief["environment_contract"]
    target_image = str(target_env["base_image"])
    declared_tools = sorted(str(name) for name in (target_env.get("base_tools") or {}))
    kwargs = dict(research_kwargs or {})
    # Source restrictions travel with research_kwargs["blocked"]; the same normalized list
    # screens the inventory text the host builds for each research attempt.
    blocked_parts = normalize_blocked(kwargs.get("blocked"))
    if "sandbox" in kwargs:
        raise ValueError(
            "pass use_sandbox=True to make_conduct_research; do not put sandbox in research_kwargs"
        )
    if "planner_brief" in kwargs or "campaign_context" in kwargs:
        raise ValueError(
            "planner_brief/campaign_context are host-owned; use planner_brief= and "
            "set_kickoff_context, not research_kwargs"
        )
    research_attempt = 0
    kickoff: dict[str, Any] = {}

    def set_kickoff_context(context: dict[str, Any] | None) -> None:
        nonlocal kickoff
        kickoff = dict(context or {})

    def conduct(brief: str) -> dict[str, Any]:
        nonlocal research_attempt
        if kickoff.get("planner_brief_sha256", frozen_sha256) != frozen_sha256:
            raise ValueError("supervisor brief hash does not match the frozen research brief")
        research_attempt += 1
        # Prefer supervisor-provided attempt index for resume-safe provider logs.
        attempt_idx = int(kickoff.get("attempts_used") or research_attempt - 1) + 1
        provider_log_prefix = f"research{attempt_idx:02d}"
        research_attempt = max(research_attempt, attempt_idx)
        run_id = new_run_id()
        out_dir = runs_dir / run_id
        catalog = CampaignCatalog(campaigns_dir)
        catalog.create_campaign(campaign_id)
        attempts_used = int(kickoff.get("attempts_used") or 0)
        attempts_max = int(kickoff.get("attempts_max") or 0) or 1
        campaign_context_arg = None
        inventory_text = kickoff.get("source_inventory_text")
        if inventory_text is None:
            try:
                inv = catalog.list_indexed_source_inventory(
                    campaign_id, max_rows=20, blocked=blocked_parts
                )
                inventory_text = inv.get("text") or ""
            except Exception as exc:
                _log.warning("source inventory failed for %s: %s", campaign_id, exc)
                inventory_text = None
        campaign_context_arg = format_campaign_context(
            attempts_used=attempts_used,
            attempts_max=attempts_max,
            prior_envelopes=list(kickoff.get("prior_envelopes") or []),
            source_inventory_text=inventory_text,
            library_attached=bool(kickoff.get("library_attached", True)),
            same_brief_history_text=kickoff.get("same_brief_history_text"),
        )
        try:
            try:
                with ExitStack() as stack:
                    sandbox = None
                    if use_sandbox:
                        sandbox = stack.enter_context(
                            Sandbox(out_dir / "workspace", sandbox_image)
                        )
                        # Host-owned facts only: the brief's target reference, whether this
                        # research container is that image, and which declared tools exist.
                        sandbox.annotate_target(target_image)
                        sandbox.probe_tools(declared_tools)
                    result = research(
                        brief,
                        out_dir=out_dir,
                        model=model,
                        client=client,
                        purpose="evidence_collection",
                        campaign_id=campaign_id,
                        campaigns_dir=campaigns_dir,
                        run_id=run_id,
                        sandbox=sandbox,
                        planner_brief=copy.deepcopy(frozen_brief),
                        campaign_context=campaign_context_arg,
                        contract_version=CANONICAL_CONTRACT_VERSION,
                        **kwargs,
                        provider_log_prefix=provider_log_prefix,
                    )
                attached = _attach_if_possible(catalog, campaign_id, run_id, out_dir)
                outcome = build_run_outcome(
                    brief=brief, run_id=run_id, out_dir=out_dir, result=result
                )
                outcome["attachment_ok"] = attached
                return outcome
            except ResearchError as exc:
                attached = _attach_if_possible(catalog, campaign_id, run_id, out_dir)
                outcome = build_run_outcome(
                    brief=brief,
                    run_id=run_id,
                    out_dir=out_dir,
                    error={"kind": "max_turns", "message": str(exc)},
                )
                outcome["attachment_ok"] = attached
                return outcome
            except Exception as exc:
                _log.exception("conduct_research failed for %s", run_id)
                if (
                    (out_dir / "run.json").is_file()
                    or (out_dir / "sources").is_dir()
                    or (out_dir / "executions").is_dir()
                ):
                    attached = _attach_if_possible(catalog, campaign_id, run_id, out_dir)
                    outcome = build_run_outcome(
                        brief=brief,
                        run_id=run_id,
                        out_dir=out_dir,
                        error={"kind": "error", "message": str(exc)},
                    )
                    outcome["attachment_ok"] = attached
                    return outcome
                return {
                    "run_id": run_id,
                    "status": "failed",
                    "brief": brief,
                    "error": {"kind": "error", "message": str(exc)},
                    "sources_fetched": [],
                    "usage": {},
                    "attachment_ok": False,
                }
        finally:
            catalog.close()

    conduct.set_kickoff_context = set_kickoff_context  # type: ignore[attr-defined]
    return conduct


def _attach_if_possible(
    catalog: CampaignCatalog, campaign_id: str, run_id: str, out_dir: Path
) -> bool:
    """Sync and attach eligible sources even on failed investigations when possible.

    Returns True when attach succeeded, False when sync/attach failed or was skipped.
    """
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return False
    try:
        catalog.sync_run_from_out_dir(out_dir)
    except Exception as exc:
        _log.warning("sync_run_from_out_dir failed for %s: %s", run_id, exc)
        return False
    try:
        catalog.attach_run(campaign_id, run_id)
        return True
    except SourceError as exc:
        _log.warning("attach_run failed for %s: %s", run_id, exc)
        return False
    except Exception as exc:
        _log.warning("attach_run unexpected failure for %s: %s", run_id, exc)
        return False


def make_search_campaign_evidence_fn(
    *,
    campaign_id: str,
    campaigns_dir: Path,
    mode: EvidenceRetrievalMode | str | None = "lexical",
    embedder: Embedder | None = None,
    blocked: Sequence[str] = (),
) -> SearchEvidenceFn:
    """Read-only catalog search for supervisor ``search_campaign_evidence``.

    ``blocked`` withholds hits whose locator matches a source restriction (see
    ``CampaignCatalog.search_evidence``).
    """
    campaigns_dir = Path(campaigns_dir)
    resolved = resolve_evidence_retrieval(None if mode is None else str(mode))
    parts = normalize_blocked(blocked)

    def search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
        catalog = CampaignCatalog(campaigns_dir)
        try:
            hits, _mode_used = catalog.search_evidence(
                campaign_id,
                query,
                top_k=top_k,
                mode=resolved,
                embedder=embedder,
                blocked=parts,
            )
            results: list[dict[str, Any]] = []
            for hit in hits:
                results.append(
                    {
                        "run_id": hit["original_run_id"],
                        "source_id": hit["original_source_id"],
                        "passage": hit.get("content") or "",
                        "start_line": hit.get("start_line"),
                        "end_line": hit.get("end_line"),
                        "captured_at": hit.get("captured_at"),
                        "url": hit.get("url") or hit.get("origin_url") or "",
                        "content_sha256": hit.get("content_sha256"),
                    }
                )
            return results
        finally:
            catalog.close()

    return search


def make_get_research_record_fn(
    *,
    campaign_id: str,
    campaigns_dir: Path,
    blocked: Sequence[str] = (),
) -> GetResearchRecordFn:
    """Read-only campaign-scoped exact lookup callback for ``get_research_record``."""
    campaigns_dir = Path(campaigns_dir)
    parts = normalize_blocked(blocked)

    def get_record(
        run_id: str,
        record_type: str,
        record_id: str,
        *,
        segment_index: int = 0,
        offset: int | None = None,
        max_chars: int = 12_000,
    ) -> dict[str, Any]:
        catalog = CampaignCatalog(campaigns_dir)
        try:
            try:
                rec = catalog.get_research_record(
                    campaign_id,
                    run_id,
                    record_type,
                    record_id,
                    segment_index=segment_index,
                    offset=offset,
                    max_chars=max_chars,
                    blocked=parts,
                )
                return {"ok": True, "record": rec}
            except (SourceError, ExecutionError) as exc:
                return {"ok": False, "error": str(exc)}
        finally:
            catalog.close()

    return get_record


def make_list_research_records_fn(
    *,
    campaign_id: str,
    campaigns_dir: Path,
    blocked: Sequence[str] = (),
) -> ListResearchRecordsFn:
    """Read-only campaign-scoped bounded discovery callback for ``list_research_records``."""
    campaigns_dir = Path(campaigns_dir)
    parts = normalize_blocked(blocked)

    def list_records(
        *,
        run_id: str | None = None,
        record_type: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        catalog = CampaignCatalog(campaigns_dir)
        try:
            try:
                page = catalog.list_research_records(
                    campaign_id,
                    run_id=run_id,
                    record_type=record_type,
                    limit=limit,
                    offset=offset,
                    blocked=parts,
                )
                return {"ok": True, **page}
            except (SourceError, ExecutionError) as exc:
                return {"ok": False, "error": str(exc)}
        finally:
            catalog.close()

    return list_records
