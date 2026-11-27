"""Offline V5 quality-review fixtures using the production review prompt and tool schema.

Each fixture under eval/fixtures/v5_quality/ is sent as one supervisor review turn:
  system : SUPERVISOR_SYSTEM_V5
  user   : SUPERVISOR_QUALITY_REVIEW + "SAVED CANDIDATE (exact)" (same shape as the live
           host note) + a read-only "RECORDED RESEARCH CONTEXT" block with attempt counts
           and the recorded probe outputs for the candidate.
  tools  : only submit_quality_review, with tool_choice forced.

Expected findings (*_expected_review.md) are never sent to the model. Each output is
written to eval/fixtures/v5_quality/reviews/<stem>.review.json with the raw tool args,
usage, the production gate's structural verdict and the fixture sha256 (for hash
preservation). Grading is manual against the hidden expectations.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/run_v5_fixture_reviews.py --use-secondary \
      --model glm-5.2 [fixture.json ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from search_agent.finish import canonical_payload_sha256  # noqa: E402
from search_agent.llm import chat_completions_create  # noqa: E402
from search_agent.planner import (  # noqa: E402
    build_requirement_inventory,
    canonical_charter_sha256,
    validate_planner_brief,
)
from search_agent.quality_gate import CANDIDATE_ID, QualityGate  # noqa: E402
from search_agent.supervisor import (  # noqa: E402
    MODEL_TIMEOUT_SECONDS,
    SUPERVISOR_MAX_OUTPUT_TOKENS,
    SUPERVISOR_QUALITY_REVIEW,
    SUPERVISOR_SYSTEM_V5,
    supervisor_tools,
)

FIXTURES = ROOT / "eval" / "fixtures" / "v5_quality"
REVIEW_TOOL = "submit_quality_review"
DEFAULT_FIXTURES = [
    "synthetic_positive_seed.json",
    "rerun8_negative_bundle.json",
    "rerun9_weak_proof_seed.json",
    "ordinary_calibration_seed.json",
    "essential_unknown_seed.json",
    "unavailable_material_seed.json",
]
ORDINARY_TURNS = 24
TAIL_TURNS = 8
ATTEMPTS_MAX = 3
REVIEW_TURN = 2  # draft at turn 1, review at turn 2 (research may reopen only in ordinary)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _review_tool() -> dict[str, Any]:
    matches = [
        t
        for t in supervisor_tools(mode="planner", contract_version="v5")
        if t["function"]["name"] == REVIEW_TOOL
    ]
    if len(matches) != 1:
        raise SystemExit(f"{REVIEW_TOOL} not found in supervisor_tools(v5)")
    return matches[0]


def _user_message(doc: dict[str, Any], inventory: list[dict[str, Any]]) -> str:
    context = doc.get("context") or {}
    candidate_block = json.dumps(
        {
            "candidate_id": CANDIDATE_ID,
            "revision": 1,
            "fingerprint": canonical_payload_sha256(doc["payload"]),
            "candidate": doc["payload"],
            "requirement_inventory": inventory,
        },
        ensure_ascii=False,
    )
    research_block = json.dumps(
        {
            "research_attempts_used": context.get("research_attempts_used", 0),
            "research_attempts_max": context.get("research_attempts_max", ATTEMPTS_MAX),
            "recorded_local_probes": context.get("recorded_local_probes", []),
        },
        ensure_ascii=False,
    )
    return (
        f"{SUPERVISOR_QUALITY_REVIEW}\nSAVED CANDIDATE (exact):\n{candidate_block}\n"
        f"RECORDED RESEARCH CONTEXT (read-only):\n{research_block}"
    )


def review_one(client: Any, model: str, path: Path, tool: dict[str, Any]) -> dict[str, Any]:
    doc = json.loads(path.read_text())
    charter = validate_planner_brief(doc["charter"])
    inventory = build_requirement_inventory(charter)
    messages = [
        {"role": "system", "content": SUPERVISOR_SYSTEM_V5},
        {"role": "user", "content": _user_message(doc, inventory)},
    ]
    response = chat_completions_create(
        client,
        model=model,
        messages=messages,
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": REVIEW_TOOL}},
        timeout=MODEL_TIMEOUT_SECONDS,
        max_tokens=SUPERVISOR_MAX_OUTPUT_TOKENS,
    )
    choice = response.choices[0]
    calls = list(choice.message.tool_calls or [])
    review_args: dict[str, Any] | None = None
    parse_error = None
    if calls:
        try:
            review_args = json.loads(calls[0].function.arguments or "{}")
        except json.JSONDecodeError as exc:
            parse_error = f"tool arguments not JSON: {exc}"

    gate = QualityGate(
        ordinary_turns=ORDINARY_TURNS, tail_turns=TAIL_TURNS, attempts_max=ATTEMPTS_MAX
    )
    gate.record_draft(
        doc["payload"], charter_sha256=canonical_charter_sha256(charter), precheck=[]
    )
    gate_errors: list[str] = []
    if review_args is not None:
        permitted = gate.research_permitted(
            turn=REVIEW_TURN, attempts_used=int(doc.get("context", {}).get("research_attempts_used", 0))
        )
        gate_errors, _record = gate.validate_review(review_args, research_permitted=permitted)
    else:
        gate_errors = [parse_error or "model made no submit_quality_review call"]

    return {
        "fixture": path.name,
        "fixture_sha256": _sha256(path),
        "model": model,
        "finish_reason": getattr(choice, "finish_reason", None),
        "usage": {
            "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
            "completion_tokens": getattr(response.usage, "completion_tokens", None),
        },
        "review_args": review_args,
        "gate_errors": gate_errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline V5 fixture quality reviews.")
    parser.add_argument("fixtures", nargs="*", default=DEFAULT_FIXTURES)
    parser.add_argument("--model", default="glm-5.2")
    parser.add_argument("--use-secondary", action="store_true")
    parser.add_argument(
        "--tag", default="", help="Suffix for repeat runs, e.g. run2 -> <stem>.run2.review.json"
    )
    args = parser.parse_args()

    if args.use_secondary:
        api_key = os.environ.get("SECONDARY_API_KEY")
        base_url = os.environ.get("SECONDARY_BASE_URL")
        if not api_key:
            raise SystemExit("SECONDARY_API_KEY is not set in environment or .env")
        client = OpenAI(api_key=api_key, base_url=base_url or None)
        print(f"endpoint=secondary ({base_url or 'default'})")
    else:
        client = OpenAI()
        print(f"endpoint=primary ({os.environ.get('OPENAI_BASE_URL') or 'default'})")
    print(f"model={args.model}")

    out_dir = FIXTURES / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    tool = _review_tool()
    for name in args.fixtures:
        path = (FIXTURES / name) if not Path(name).is_absolute() else Path(name)
        print(f"\n== {path.name}")
        result = review_one(client, args.model, path, tool)
        suffix = f".{args.tag}" if args.tag else ""
        out = out_dir / f"{path.stem}{suffix}.review.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        decision = (result["review_args"] or {}).get("decision")
        print(f"decision={decision} gate_errors={result['gate_errors']} out={out.name}")


if __name__ == "__main__":
    main()
