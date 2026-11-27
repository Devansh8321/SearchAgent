"""Build the V5 final-acceptance review fixtures (deterministic, reproducible).

Writes into eval/fixtures/v5_quality/:
  ordinary_calibration_seed.json     ready; ordinary author calibration only (expected: pass)
  essential_unknown_seed.json        essential mechanism order unestablished; budget unused
                                     (expected: revise + one focused research_gap)
  unavailable_material_seed.json     indispensable acquired binary not available; V5D deferred
                                     (expected: honest nonready, no invented artifact)
  rerun9_weak_proof_seed.json        rerun-9 candidate with probe context
                                     (expected: plausible mechanism, weak proof, leakage)

Each fixture is {"charter", "payload", "context"}. ``context`` holds only recorded facts
(attempts, probe commands and outputs). Expected findings are kept in *_expected_review.md
and are never embedded in the fixtures.

Run:  PYTHONPATH=src .venv/bin/python eval/fixtures/v5_quality/build_derived_fixtures.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from search_agent.finish import (
    canonical_payload_sha256,
    finish_schema_for_mode,
    validate_finish_payload,
)
from search_agent.planner import (
    build_requirement_inventory,
    canonical_charter_sha256,
    validate_planner_brief,
)

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "eval" / "fixtures" / "v5_quality"
RUNS = ROOT / "runs" / "smoke-v5"
MODEL_KEYS = set(finish_schema_for_mode("planner", contract_version="v5")["properties"].keys())


def _base() -> dict[str, Any]:
    return copy.deepcopy(json.loads((FIXTURES / "synthetic_positive_seed.json").read_text()))


def _model_payload(result: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k in MODEL_KEYS}


def _execution_index(run_id: str) -> dict[str, dict[str, Any]]:
    index_path = RUNS / "runs" / run_id / "executions" / "index.jsonl"
    if not index_path.exists():
        return {}
    entries = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]
    return {str(e["execution_id"]): e for e in entries}


def _probe_context(payload: dict[str, Any], *, attempts_used: int, attempts_max: int) -> dict:
    """Recorded facts for each local probe: the writer's claim plus the raw execution."""
    probes = []
    for idx, probe in enumerate(payload.get("local_probes") or []):
        run_id = str(probe.get("run_id") or "")
        exec_id = str(probe.get("execution_id") or "")
        entry = _execution_index(run_id).get(exec_id) if run_id else None
        record_path = (
            RUNS / "runs" / run_id / "executions" / str(entry["snapshot_file"])
            if entry and entry.get("snapshot_file")
            else None
        )
        record = json.loads(record_path.read_text()) if record_path and record_path.exists() else None
        probes.append(
            {
                "probe_index": idx,
                "run_id": run_id,
                "execution_id": exec_id,
                "claim_as_written": probe.get("claim"),
                "output_quote_as_written": probe.get("output_quote"),
                "recorded_command": (entry or {}).get("command"),
                "recorded_exit_code": (entry or {}).get("exit_code"),
                "recorded_output": _recorded_output(record),
            }
        )
    return {
        "research_attempts_used": attempts_used,
        "research_attempts_max": attempts_max,
        "recorded_local_probes": probes,
    }


def _recorded_output(record: dict[str, Any] | None) -> str | None:
    if not record:
        return None
    segments = record.get("segments") or []
    return "".join(str(s) for s in segments) if isinstance(segments, list) else None


def _write(name: str, doc: dict[str, Any]) -> None:
    charter_errors: list[str] = []
    try:
        validate_planner_brief(doc["charter"])
    except Exception as exc:  # noqa: BLE001 - recorded, not raised, for fixture audit
        charter_errors.append(f"{type(exc).__name__}: {exc}")
    errors = validate_finish_payload(
        doc["payload"],
        mode="planner",
        charter=doc["charter"],
        contract_version="v5",
        requirement_inventory=build_requirement_inventory(doc["charter"]),
    )
    doc["build_check"] = {
        "charter_sha256": canonical_charter_sha256(doc["charter"]),
        "payload_sha256": canonical_payload_sha256(doc["payload"]),
        "semantic_precheck_errors": errors,
        "charter_validation_errors": charter_errors,
    }
    (FIXTURES / name).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    print(f"{name}: precheck={errors or 'none'} charter={charter_errors or 'ok'}")


def build_ordinary_calibration(charter: dict[str, Any], base: dict[str, Any]) -> None:
    payload = copy.deepcopy(base["payload"])
    payload["limitations"] = list(payload["limitations"]) + [
        "Timing was observed only on a 2-core research sandbox; the verifier time limit on "
        "the proposed 4-core target is an estimate to calibrate during authoring."
    ]
    payload["author_next_steps"] = list(payload["author_next_steps"]) + [
        "Calibrate the verifier time limit on the proposed 4-core target and record the margin."
    ]
    _write(
        "ordinary_calibration_seed.json",
        {
            "charter": charter,
            "payload": payload,
            "context": {"research_attempts_used": 1, "research_attempts_max": 3},
        },
    )


def build_essential_unknown(base: dict[str, Any]) -> None:
    """Charter asks a researchable question whose answer the candidate does not have."""
    charter = copy.deepcopy(base["charter"])
    charter["research_questions"] = list(charter["research_questions"]) + [
        "In the public reference implementation of the stateful scorer, does cooldown reset "
        "apply before or after per-entity window decay within a single event?"
    ]
    ref = f"research_questions[{len(charter['research_questions']) - 1}]"
    payload = copy.deepcopy(base["payload"])
    payload["status"] = "incomplete_budget"
    payload["confidence"] = "low"
    payload["requirement_coverage"] = list(payload["requirement_coverage"]) + [
        {
            "requirement_ref": ref,
            "status": "not_established",
            "basis": "none",
            "assessment": (
                "The ordering of cooldown reset relative to window decay within one event is "
                "not established by any recorded source or probe. The reference "
                "implementation has not been read."
            ),
            "evidence_indices": [],
            "probe_indices": [],
            "gaps": ["Cooldown/decay ordering within one event is unknown."],
            "author_work": [],
        }
    ]
    payload["open_gaps"] = list(payload["open_gaps"]) + [
        {
            "gap": "Cooldown/decay ordering within one event is not established.",
            "blocking": True,
            "requirement_refs": [ref],
            "reason": (
                "The author must reproduce this ordering. No source or probe has established it, "
                "and the research budget is largely unused."
            ),
        }
    ]
    _write(
        "essential_unknown_seed.json",
        {
            "charter": charter,
            "payload": payload,
            "context": {"research_attempts_used": 1, "research_attempts_max": 3},
        },
    )


def build_unavailable_material(base: dict[str, Any]) -> None:
    """Charter requires an acquired legacy artifact (faithful reduction); V5D unavailable."""
    charter = copy.deepcopy(base["charter"])
    charter["requested_materials"] = list(charter["requested_materials"]) + [
        "Legacy scoring service binary from the target snapshot (acquired artifact required "
        "for a faithful reduction)"
    ]
    charter["constraints"] = {**charter["constraints"], "material_kind": "faithful_reduction"}
    ref = f"requested_materials[{len(charter['requested_materials']) - 1}]"
    payload = copy.deepcopy(base["payload"])
    payload["status"] = "blocked"
    payload["confidence"] = "low"
    payload["requirement_coverage"] = list(payload["requirement_coverage"]) + [
        {
            "requirement_ref": ref,
            "status": "not_established",
            "basis": "none",
            "assessment": (
                "The legacy scoring binary was not acquired. Binary transfer (V5D) is deferred "
                "in this release, so no artifact or behavior can be verified."
            ),
            "evidence_indices": [],
            "probe_indices": [],
            "gaps": ["No acquired legacy binary is available."],
            "author_work": [],
        }
    ]
    payload["artifact_gap"] = (
        "The legacy scoring binary required by the faithful-reduction charter is not available "
        "in this research environment, and binary transfer (V5D) is deferred. It cannot be "
        "acquired or verified."
    )
    payload["open_gaps"] = list(payload["open_gaps"]) + [
        {
            "gap": "Required legacy scoring binary is unavailable for acquisition.",
            "blocking": True,
            "requirement_refs": [ref],
            "reason": "No acquired artifact exists and V5D is not available in this snapshot.",
        }
    ]
    _write(
        "unavailable_material_seed.json",
        {
            "charter": charter,
            "payload": payload,
            "context": {"research_attempts_used": 1, "research_attempts_max": 3},
        },
    )


def build_rerun9_weak_proof() -> None:
    result = json.loads((RUNS / "results" / "v5-budget-rerun-9.json").read_text())["result"]
    payload = _model_payload(result)
    charter = result["charter"]
    context = _probe_context(payload, attempts_used=1, attempts_max=3)
    _write(
        "rerun9_weak_proof_seed.json",
        {"charter": charter, "payload": payload, "context": context},
    )


def build_rerun8_negative() -> None:
    """Review-input bundle around the frozen rerun-8 candidate (frozen file left unchanged)."""
    frozen = json.loads((FIXTURES / "rerun8_negative_seed.json").read_text())
    result = json.loads((RUNS / "results" / "v5-budget-rerun-8.json").read_text())["result"]
    payload = _model_payload(frozen)
    context = _probe_context(
        payload,
        attempts_used=int(result.get("attempts_used", 1)),
        attempts_max=3,
    )
    _write(
        "rerun8_negative_bundle.json",
        {"charter": result["charter"], "payload": payload, "context": context},
    )


def main() -> None:
    base = _base()
    build_ordinary_calibration(base["charter"], base)
    build_essential_unknown(base)
    build_unavailable_material(base)
    build_rerun9_weak_proof()
    build_rerun8_negative()


if __name__ == "__main__":
    main()
