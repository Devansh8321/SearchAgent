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

CONTRACT_VERSIONS = frozenset({"v4", "v5a", "v5"})
_CONTRACT_ALIASES = {
    "v4": "v4",
    "4.0": "v4",
    "v5a": "v5a",
    "5.0-alpha": "v5a",
    "v5": "v5",
    "5.0": "v5",
}
_OUTPUT_CONTRACT_VERSION = {
    "v4": "4.0",
    "v5a": "5.0-alpha",
    "v5": "5.0",
}


def normalize_contract_version(version: str | None) -> str:
    """Normalize an explicit contract version selector to 'v4', 'v5a', or 'v5'."""
    if version is None:
        return "v4"
    key = str(version).strip().lower()
    if key not in _CONTRACT_ALIASES:
        raise ValueError(
            f"unknown contract_version {version!r}; expected one of {sorted(CONTRACT_VERSIONS)}"
        )
    return _CONTRACT_ALIASES[key]


def is_v5_contract(version: str | None) -> bool:
    return normalize_contract_version(version) in {"v5a", "v5"}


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
