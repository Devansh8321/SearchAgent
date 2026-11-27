"""Shared access to the frozen upstream planner briefs used by V5.1 tests.

The briefs under ``eval/hq/<name>/input`` are byte-identical copies of the HQ
inputs; tests load them directly so the contract is exercised on real data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def hq_dir(name: str = "vpp-training") -> Path:
    return ROOT / "eval" / "hq" / name


def load_brief(name: str = "vpp-training") -> dict[str, Any]:
    return json.loads((hq_dir(name) / "input" / "planner-brief.json").read_text(encoding="utf-8"))
