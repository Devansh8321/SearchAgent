"""V3-C host orchestration: real conduct_research + catalog search callbacks."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

from .agent import ResearchError, research
from .campaign import CampaignCatalog
from .embeddings import Embedder
from .evidence_retrieval import EvidenceRetrievalMode, resolve_evidence_retrieval
from .outcome import build_run_outcome
from .run_meta import new_run_id
from .sandbox import DEFAULT_IMAGE, Sandbox
from .sources import SourceError

_log = logging.getLogger(__name__)

ConductResearch = Callable[[str], dict[str, Any]]
SearchEvidenceFn = Callable[[str, int], list[dict[str, Any]]]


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
) -> ConductResearch:
    """Build an awaited conduct_research callback for ``run_supervisor``.

    Host fixes campaign identity and directories. The supervisor supplies only ``brief``.
    Budget counters are applied by ``run_supervisor`` after this returns — do not add them here.

    When ``use_sandbox`` is true, each research run gets its own Docker sandbox under
    ``<run_out>/workspace`` (bash + read_sandbox_file), torn down when that run ends.
    """
    campaigns_dir = Path(campaigns_dir)
    runs_dir = Path(runs_dir)
    kwargs = dict(research_kwargs or {})
    if "sandbox" in kwargs:
        raise ValueError(
            "pass use_sandbox=True to make_conduct_research; do not put sandbox in research_kwargs"
        )
    research_attempt = 0

    def conduct(brief: str) -> dict[str, Any]:
        nonlocal research_attempt
        research_attempt += 1
        provider_log_prefix = f"research{research_attempt:02d}"
        run_id = new_run_id()
        out_dir = runs_dir / run_id
        catalog = CampaignCatalog(campaigns_dir)
        catalog.create_campaign(campaign_id)
        try:
            try:
                with ExitStack() as stack:
                    sandbox = None
                    if use_sandbox:
                        sandbox = stack.enter_context(
                            Sandbox(out_dir / "workspace", sandbox_image)
                        )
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
                        **kwargs,
                        provider_log_prefix=provider_log_prefix,
                    )
                _attach_if_possible(catalog, campaign_id, run_id, out_dir)
                return build_run_outcome(
                    brief=brief, run_id=run_id, out_dir=out_dir, result=result
                )
            except ResearchError as exc:
                _attach_if_possible(catalog, campaign_id, run_id, out_dir)
                return build_run_outcome(
                    brief=brief,
                    run_id=run_id,
                    out_dir=out_dir,
                    error={"kind": "max_turns", "message": str(exc)},
                )
            except Exception as exc:
                _log.exception("conduct_research failed for %s", run_id)
                if (out_dir / "run.json").is_file() or (out_dir / "sources").is_dir():
                    _attach_if_possible(catalog, campaign_id, run_id, out_dir)
                    return build_run_outcome(
                        brief=brief,
                        run_id=run_id,
                        out_dir=out_dir,
                        error={"kind": "error", "message": str(exc)},
                    )
                return {
                    "run_id": run_id,
                    "status": "failed",
                    "brief": brief,
                    "error": {"kind": "error", "message": str(exc)},
                    "sources_fetched": [],
                    "usage": {},
                }
        finally:
            catalog.close()

    return conduct


def _attach_if_possible(
    catalog: CampaignCatalog, campaign_id: str, run_id: str, out_dir: Path
) -> None:
    """Sync and attach eligible sources even on failed investigations when possible."""
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return
    try:
        catalog.sync_run_from_out_dir(out_dir)
    except Exception as exc:
        _log.warning("sync_run_from_out_dir failed for %s: %s", run_id, exc)
        return
    try:
        catalog.attach_run(campaign_id, run_id)
    except SourceError as exc:
        _log.warning("attach_run failed for %s: %s", run_id, exc)
    except Exception as exc:
        _log.warning("attach_run unexpected failure for %s: %s", run_id, exc)


def make_search_campaign_evidence_fn(
    *,
    campaign_id: str,
    campaigns_dir: Path,
    mode: EvidenceRetrievalMode | str | None = "lexical",
    embedder: Embedder | None = None,
) -> SearchEvidenceFn:
    """Read-only catalog search for supervisor ``search_campaign_evidence``."""
    campaigns_dir = Path(campaigns_dir)
    resolved = resolve_evidence_retrieval(None if mode is None else str(mode))

    def search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
        catalog = CampaignCatalog(campaigns_dir)
        try:
            hits, _mode_used = catalog.search_evidence(
                campaign_id,
                query,
                top_k=top_k,
                mode=resolved,
                embedder=embedder,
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
