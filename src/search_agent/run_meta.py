"""Run identity and lifecycle metadata for research() out directories."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

OUTCOMES = frozenset(
    {
        "seed_accepted",
        "findings_accepted",
        "max_turns_exhausted",
        "no_accepted_submission",
        "error",
        "interrupted",
    }
)

CANONICAL_CONTRACT_VERSION = "v5.1"
CONTRACT_VERSIONS = frozenset({CANONICAL_CONTRACT_VERSION})
_CONTRACT_ALIASES = {"v5.1": "v5.1", "5.1": "v5.1"}
# Generation contracts that are no longer accepted by production code. Their saved
# records can only be read through an archived tag; they never satisfy the V5.1 gate.
RETIRED_CONTRACT_VERSIONS = frozenset({"v4", "4.0", "v5a", "5.0-alpha", "v5", "5.0"})
_OUTPUT_CONTRACT_VERSION = {"v5.1": "5.1"}


# Canonical V5.1 campaign budgets (revised direction Section 12). The CLI and
# run_supervisor defaults both come from here so the recorded config cannot drift.
CAMPAIGN_BUDGET_DEFAULTS: dict[str, int] = {
    "max_research_runs": 3,
    "max_supervisor_turns": 24,
    "review_tail_turns": 8,
    "research_turns": 30,
    "max_searches": 10,
    "max_reads": 15,
}


def campaign_run_config(**overrides: Any) -> dict[str, Any]:
    """Actual campaign configuration, recorded in the saved campaign output.

    Unknown keys are rejected so a typo cannot silently fall back to a default.
    """
    unknown = sorted(set(overrides) - set(CAMPAIGN_BUDGET_DEFAULTS) - {
        "evidence_retrieval", "sandbox_enabled", "sandbox_image", "require_target_image",
        "blocked_patterns", "campaign_history_enabled",
    })
    if unknown:
        raise ValueError(f"unknown campaign config keys: {', '.join(unknown)}")
    config: dict[str, Any] = dict(CAMPAIGN_BUDGET_DEFAULTS)
    config.update(overrides)
    return config


def normalize_contract_version(version: str | None) -> str:
    """Normalize the contract selector. Only ``v5.1`` (serialized ``5.1``) is accepted.

    ``None`` selects the canonical contract. Retired generation versions raise with
    migration guidance instead of falling through to an older code path.
    """
    if version is None:
        return CANONICAL_CONTRACT_VERSION
    key = str(version).strip().lower()
    if key in _CONTRACT_ALIASES:
        return _CONTRACT_ALIASES[key]
    if key in RETIRED_CONTRACT_VERSIONS:
        raise ValueError(
            f"contract_version {version!r} is retired; the only supported contract is "
            f"{CANONICAL_CONTRACT_VERSION!r}, which requires the full upstream planner brief"
        )
    raise ValueError(
        f"unknown contract_version {version!r}; expected {CANONICAL_CONTRACT_VERSION!r}"
    )


def is_v5_contract(version: str | None) -> bool:
    """True for the V5.1 contract. Kept as the single predicate for callers."""
    return normalize_contract_version(version) == CANONICAL_CONTRACT_VERSION


def output_contract_version(version: str | None) -> str:
    return _OUTPUT_CONTRACT_VERSION[normalize_contract_version(version)]


def new_run_id() -> str:
    return f"run-{uuid.uuid4().hex[:12]}"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def assert_fresh_out_dir(out_dir: Path) -> None:
    """Refuse reuse of a populated run directory (failed or successful).

    Prevents SourceStore from restarting ``src_000001`` on top of an old index.
    """
    markers = (
        out_dir / "result.json",
        out_dir / "transcript.json",
        out_dir / "run.json",
    )
    for path in markers:
        if path.exists():
            raise FileExistsError(
                f"{out_dir} already holds {path.name}; use a new directory"
            )
    sources = out_dir / "sources"
    if sources.is_dir() and any(sources.iterdir()):
        raise FileExistsError(
            f"{out_dir} already holds sources/; use a new directory"
        )
    provider = out_dir / "provider"
    if provider.is_dir() and any(provider.iterdir()):
        raise FileExistsError(
            f"{out_dir} already holds provider/; use a new directory"
        )


def write_run_manifest(out_dir: Path, payload: dict[str, Any]) -> Path:
    """Write ``run.json`` (UTF-8 JSON)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "run.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return path


def load_run_manifest(out_dir: Path) -> dict[str, Any] | None:
    path = out_dir / "run.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())
