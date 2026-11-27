"""Researcher-level research directions carried on the handoff (V5.1 follow-up, Section 2).

A direction is the researcher's own account of one line of investigation: what it examined,
the disposition it reached in that run, and a reason only when a rejection or limitation was
actually observed. Directions are planning metadata. They are never citable evidence, never
establish a material as selected, and absence of a direction means nothing was established.

This module only normalizes and bounds what the researcher submitted. Cross-checking source and
execution IDs against the run and reconciling against the accepted seed happens in the campaign
summary builder, not at submit, so a direction never adds a submission gate.
"""

from __future__ import annotations

from typing import Any

DIRECTION_DISPOSITIONS = ("investigated", "selected", "rejected", "unresolved", "unknown")
MAX_DIRECTIONS = 8
MAX_DIRECTION_CHARS = 200
MAX_DIRECTION_REASON_CHARS = 400
MAX_DIRECTION_REFS = 8


def _text(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit].rstrip()


def _refs(value: Any) -> list[str]:
    refs: list[str] = []
    for item in value if isinstance(value, list) else []:
        ref = _text(item, 80)
        if ref and ref not in refs:
            refs.append(ref)
        if len(refs) >= MAX_DIRECTION_REFS:
            break
    return refs


def normalize_directions(raw: Any) -> list[dict[str, Any]]:
    """Bounded, schema-shaped copy of a researcher's ``directions`` list.

    Entries without a direction text or with an unknown disposition are dropped. An empty
    reason is omitted rather than filled in, so a missing reason stays unknown downstream.
    """
    normalized: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        direction = _text(item.get("direction"), MAX_DIRECTION_CHARS)
        disposition = str(item.get("disposition") or "")
        if not direction or disposition not in DIRECTION_DISPOSITIONS:
            continue
        entry: dict[str, Any] = {"direction": direction, "disposition": disposition}
        reason = _text(item.get("reason"), MAX_DIRECTION_REASON_CHARS)
        if reason:
            entry["reason"] = reason
        source_ids = _refs(item.get("source_ids"))
        if source_ids:
            entry["source_ids"] = source_ids
        execution_ids = _refs(item.get("execution_ids"))
        if execution_ids:
            entry["execution_ids"] = execution_ids
        normalized.append(entry)
        if len(normalized) >= MAX_DIRECTIONS:
            break
    return normalized
