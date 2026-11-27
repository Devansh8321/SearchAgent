"""Host run-outcome envelopes for supervisor handoff."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .directions import normalize_directions
from .run_meta import load_run_manifest

MAX_SOURCE_LEADS = 20
MAX_EXECUTION_LEADS = 15
LEAD_COMMAND_CHARS = 180
LEAD_OUTPUT_CHARS = 180


def _short(text: str, limit: int) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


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

    Host supplies run_id, status, brief, budget, and bounded source/execution leads.
    Findings, local_probes, and investigation_summary come only from a successful
    researcher submission — never invented. Failed runs still expose bounded source
    and execution leads so the supervisor can recover authorized records via
    ``get_research_record`` / ``list_research_records``.
    """
    out_dir = Path(out_dir)
    meta = load_run_manifest(out_dir) or {}
    usage = (result or {}).get("usage") or meta.get("usage") or {}
    sources_fetched, sources_total = _source_leads(out_dir)
    executions_recorded, executions_total = _execution_leads(out_dir)
    contract_tag = str(
        (result or {}).get("contract_version") or meta.get("contract_version") or ""
    )
    is_v5 = contract_tag.startswith("5.")

    budget: dict[str, Any] = {}
    if runs_used is not None:
        budget["runs_used"] = runs_used
    if runs_remaining is not None:
        budget["runs_remaining"] = runs_remaining

    lead_extras: dict[str, Any] = {}
    if sources_total > len(sources_fetched):
        lead_extras["sources_total"] = sources_total
    if executions_recorded or is_v5:
        lead_extras["executions_recorded"] = executions_recorded
        lead_extras["executions_total"] = executions_total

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
            **lead_extras,
            "usage": usage,
            **budget,
        }
        if "local_probes" in result or is_v5:
            envelope["local_probes"] = [
                {
                    "execution_id": str(item.get("execution_id") or ""),
                    "output_quote": str(item.get("output_quote") or ""),
                    "claim": str(item.get("claim") or ""),
                    "limitations": list(item.get("limitations") or []),
                    **(
                        {"command": str(item["command"])}
                        if isinstance(item.get("command"), str) and item["command"]
                        else {}
                    ),
                }
                for item in (result.get("local_probes") or [])
                if isinstance(item, dict)
            ]
        summary = result.get("investigation_summary")
        if isinstance(summary, dict):
            envelope["investigation_summary"] = {
                "examined": list(summary.get("examined") or []),
                "established": str(summary.get("established") or ""),
                "limitations": str(summary.get("limitations") or ""),
            }
            directions = normalize_directions(summary.get("directions"))
            if directions:
                envelope["investigation_summary"]["directions"] = directions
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
        **lead_extras,
        "usage": usage,
        **budget,
    }


def _source_leads(out_dir: Path) -> tuple[list[dict[str, str]], int]:
    index = out_dir / "sources" / "index.jsonl"
    if not index.is_file():
        return [], 0
    leads: list[dict[str, str]] = []
    total = 0
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        total += 1
        if len(leads) >= MAX_SOURCE_LEADS:
            continue
        lead = {
            "source_id": str(record.get("source_id") or ""),
            "url": str(record.get("url") or ""),
        }
        title = record.get("title")
        if isinstance(title, str) and title.strip():
            lead["title"] = title.strip()
        leads.append(lead)
    return leads, total


def _execution_leads(out_dir: Path) -> tuple[list[dict[str, Any]], int]:
    index = out_dir / "executions" / "index.jsonl"
    if not index.is_file():
        return [], 0
    leads: list[dict[str, Any]] = []
    total = 0
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        total += 1
        if len(leads) >= MAX_EXECUTION_LEADS:
            continue
        leads.append(
            {
                "execution_id": str(record.get("execution_id") or ""),
                "status": str(record.get("status") or ""),
                "exit_code": record.get("exit_code"),
                "command_preview": _short(str(record.get("command") or ""), LEAD_COMMAND_CHARS),
                "output_preview": _short(
                    str(record.get("output_preview") or ""), LEAD_OUTPUT_CHARS
                ),
                "capture_truncated": bool(record.get("capture_truncated", False)),
            }
        )
    return leads, total
