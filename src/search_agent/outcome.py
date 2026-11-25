"""Host run-outcome envelopes for supervisor handoff."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .run_meta import load_run_manifest


def build_run_outcome(
    *,
    brief: str,
    run_id: str,
    out_dir: Path,
    result: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
    runs_used: int | None = None,
    runs_remaining: int | None = None,
) -> dict[str, Any]:
    """Normalize a research run into the conduct_research envelope.

    Host supplies run_id, status, brief, budget, and source leads.
    Findings and investigation_summary come only from a successful researcher
    submission — never invented. No unresolved_questions field.
    """
    out_dir = Path(out_dir)
    meta = load_run_manifest(out_dir) or {}
    usage = (result or {}).get("usage") or meta.get("usage") or {}
    sources_fetched = _source_leads(out_dir)
    budget: dict[str, Any] = {}
    if runs_used is not None:
        budget["runs_used"] = runs_used
    if runs_remaining is not None:
        budget["runs_remaining"] = runs_remaining

    if result is not None and error is None:
        findings = [
            {
                "claim": item["claim"],
                "source_id": item["source_id"],
                "quote": item["quote"],
            }
            for item in (result.get("findings") or [])
            if isinstance(item, dict)
        ]
        envelope: dict[str, Any] = {
            "run_id": run_id,
            "status": "completed",
            "brief": brief,
            "findings": findings,
            "sources_fetched": sources_fetched,
            "usage": usage,
            **budget,
        }
        summary = result.get("investigation_summary")
        if isinstance(summary, dict):
            envelope["investigation_summary"] = {
                "examined": list(summary.get("examined") or []),
                "established": str(summary.get("established") or ""),
                "limitations": str(summary.get("limitations") or ""),
            }
        return envelope

    return {
        "run_id": run_id,
        "status": "failed",
        "brief": brief,
        "error": error
        or {
            "kind": meta.get("outcome") or "failed",
            "message": "research run ended without accepted findings",
        },
        "sources_fetched": sources_fetched,
        "usage": usage,
        **budget,
    }


def _source_leads(out_dir: Path) -> list[dict[str, str]]:
    index = out_dir / "sources" / "index.jsonl"
    if not index.is_file():
        return []
    leads: list[dict[str, str]] = []
    for line in index.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        lead = {
            "source_id": str(record.get("source_id") or ""),
            "url": str(record.get("url") or ""),
        }
        title = record.get("title")
        if isinstance(title, str) and title.strip():
            lead["title"] = title.strip()
        leads.append(lead)
    return leads
