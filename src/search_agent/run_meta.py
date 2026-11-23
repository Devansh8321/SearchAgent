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
        "max_turns_exhausted",
        "no_accepted_submission",
        "error",
        "interrupted",
    }
)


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
