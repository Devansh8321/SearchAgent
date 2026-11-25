"""V4 condensed planner-brief intake (Issue #1 format)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import jsonschema

PLANNER_BRIEF_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "schemas" / "planner_brief.json"
)


def load_planner_brief_schema() -> dict[str, Any]:
    return json.loads(PLANNER_BRIEF_SCHEMA_PATH.read_text())


def validate_planner_brief(charter: Any) -> dict[str, Any]:
    """Validate and return a deep copy of the condensed planner brief.

    Preserves unfamiliar constraint keys. Raises ``jsonschema.ValidationError``
    or ``ValueError`` on invalid input.
    """
    if not isinstance(charter, dict):
        raise ValueError("planner brief must be a JSON object")
    schema = load_planner_brief_schema()
    jsonschema.validate(charter, schema)
    return copy.deepcopy(charter)
