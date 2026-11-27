"""Full-V5 host-enforced draft -> quality review -> finalize gate.

Pure state and validation logic. The supervisor loop (``supervisor.run_supervisor``)
owns model turns, dispatch and persistence; this module owns the candidate store,
review validation, phase routing, and budget rules for the V5.1 contract.

Phases (per model turn, determined at turn start):
  research        conduct_research (ordinary turns, attempts remaining), draft_campaign
  quality_review  submit_quality_review only
  revision        draft_campaign only (after a revise/unresolved review)
  finalize        finish_campaign only (after an eligible review)

Read-only lookups (search/list/get) are available in every phase, subject to a cap.
Only one phase-changing tool may succeed per model response.
"""

from __future__ import annotations

import copy
from typing import Any

import jsonschema

from .finish import (
    QUALITY_REVIEW_MARKER,
    _format_schema_error,
    canonical_payload_sha256,
    finish_schema,
    review_record_sha256,
)

GATE_MARKER = QUALITY_REVIEW_MARKER
CANDIDATE_ID = "candidate_001"

PHASE_RESEARCH = "research"
PHASE_QUALITY_REVIEW = "quality_review"
PHASE_REVISION = "revision"
PHASE_FINALIZE = "finalize"

RESEARCH_TOOL = "conduct_research"
DRAFT_TOOL = "draft_campaign"
REVIEW_TOOL = "submit_quality_review"
FINISH_TOOL = "finish_campaign"
READ_ONLY_TOOLS = frozenset(
    {"search_campaign_evidence", "get_research_record", "list_research_records"}
)
STATE_CHANGING_TOOLS = frozenset({RESEARCH_TOOL, DRAFT_TOOL, REVIEW_TOOL, FINISH_TOOL})

REVIEW_DIMENSIONS = (
    "causal_and_evidence",
    "source_independence",
    "solver_work",
    "public_solvability_leakage",
    "verification_constructibility",
    "readiness_and_research_efficiency",
    "charter_and_workflow_fidelity",
)
REVIEW_ASSESSMENTS = ("adequate", "needs_refinement", "critical_issue")
REVIEW_DECISIONS = ("pass", "revise", "unresolved")
HONEST_NONREADY_STATUSES = ("incomplete_budget", "blocked")

# Protected tail reserve after a research turn: draft, review, finish.
REVIEW_TAIL_RESERVE = 3
READ_ONLY_CALL_CAP = 60
MAX_REPORTED_ERRORS = 12


def structural_errors(payload: Any) -> list[str]:
    """Schema-only checks used to reject a draft; semantic checks are prechecks."""
    if not isinstance(payload, dict):
        return ["draft_campaign requires one JSON object with the full 18-field seed"]
    schema = finish_schema()
    errors = sorted(
        jsonschema.Draft7Validator(schema).iter_errors(payload),
        key=lambda e: ([str(p) for p in e.absolute_path], e.message),
    )
    formatted = [_format_schema_error(e) for e in errors[:MAX_REPORTED_ERRORS]]
    if len(errors) > MAX_REPORTED_ERRORS:
        formatted.append(f"... and {len(errors) - MAX_REPORTED_ERRORS} more schema error(s).")
    return formatted


def honest_nonready(payload: dict[str, Any]) -> bool:
    return str(payload.get("status") or "") in HONEST_NONREADY_STATUSES


class QualityGate:
    """Host-owned candidate revisions, review records and phase state."""

    def __init__(
        self,
        *,
        ordinary_turns: int,
        tail_turns: int,
        attempts_max: int,
    ) -> None:
        self.ordinary_turns = int(ordinary_turns)
        self.tail_turns = int(tail_turns)
        self.attempts_max = int(attempts_max)
        self.phase = PHASE_RESEARCH
        self.revision = 0
        self.payload: dict[str, Any] | None = None
        self.fingerprint: str | None = None
        self.brief_sha256: str | None = None
        self.reviews: list[dict[str, Any]] = []
        self.research_focus: str | None = None
        self.last_errors: list[str] = []
        self.read_only_calls = 0
        self.events: list[dict[str, Any]] = []

    @property
    def total_turns(self) -> int:
        return self.ordinary_turns + self.tail_turns

    def in_tail(self, turn: int) -> bool:
        return turn > self.ordinary_turns

    def research_permitted(self, *, turn: int, attempts_used: int) -> bool:
        """Whether a review at ``turn`` may reopen research (next turn, ordinary only)."""
        # Research runs on the next turn (must be ordinary); draft, review and finish
        # then need REVIEW_TAIL_RESERVE turns inside the total allowance.
        next_turn = turn + 1
        return (
            attempts_used < self.attempts_max
            and next_turn <= self.ordinary_turns
            and next_turn + REVIEW_TAIL_RESERVE <= self.total_turns
        )

    def allowed_tools(self, *, turn: int, attempts_remaining: int) -> set[str]:
        allowed = set(READ_ONLY_TOOLS)
        tail = self.in_tail(turn)
        if self.phase == PHASE_RESEARCH:
            allowed.add(DRAFT_TOOL)
            if not tail and attempts_remaining > 0:
                allowed.add(RESEARCH_TOOL)
        elif self.phase == PHASE_QUALITY_REVIEW:
            allowed.add(REVIEW_TOOL)
        elif self.phase == PHASE_REVISION:
            allowed.add(DRAFT_TOOL)
        elif self.phase == PHASE_FINALIZE:
            allowed.add(FINISH_TOOL)
        return allowed

    def latest_review(self) -> dict[str, Any] | None:
        for review in reversed(self.reviews):
            if review["revision"] == self.revision:
                return review
        return None

    def _ack(self, *, precheck: list[str]) -> dict[str, Any]:
        return {
            "ok": True,
            "candidate_id": CANDIDATE_ID,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "next_phase": PHASE_QUALITY_REVIEW,
            "precheck_notes": precheck[:MAX_REPORTED_ERRORS],
        }

    def record_draft(
        self,
        payload: dict[str, Any],
        *,
        brief_sha256: str | None,
        precheck: list[str],
    ) -> dict[str, Any]:
        """Persist a structurally valid draft as a new revision (or reuse identical)."""
        fingerprint = canonical_payload_sha256(payload)
        self.brief_sha256 = brief_sha256
        self.last_errors = []
        if self.payload is not None and fingerprint == self.fingerprint:
            # Identical canonical payload: same revision, but still needs a fresh
            # review. It never inherits a previous review decision.
            self.phase = PHASE_QUALITY_REVIEW
            self.events.append({"event": "draft_identical", "revision": self.revision})
            return self._ack(precheck=precheck)
        self.revision += 1
        self.payload = copy.deepcopy(payload)
        self.fingerprint = fingerprint
        self.phase = PHASE_QUALITY_REVIEW
        self.events.append(
            {
                "event": "draft",
                "revision": self.revision,
                "fingerprint": fingerprint,
                "precheck_count": len(precheck),
            }
        )
        return self._ack(precheck=precheck)

    def check_reference(self, args: dict[str, Any]) -> str | None:
        """Shared candidate_id/revision check for review and finish calls."""
        if args.get("candidate_id") != CANDIDATE_ID:
            return f"candidate_id must be {CANDIDATE_ID!r}"
        rev = args.get("revision")
        if not isinstance(rev, int) or isinstance(rev, bool):
            return "revision must be an integer"
        if self.payload is None:
            return "no draft candidate exists; call draft_campaign first"
        if rev != self.revision:
            return (
                f"revision {rev} is stale or unknown; the current candidate is "
                f"revision {self.revision}"
            )
        return None

    def validate_review(
        self, args: dict[str, Any], *, research_permitted: bool
    ) -> tuple[list[str], dict[str, Any] | None]:
        if not isinstance(args, dict):
            return ["submit_quality_review requires one JSON object"], None
        errors: list[str] = []
        ref_error = self.check_reference(args)
        if ref_error:
            errors.append(ref_error)
        decision = args.get("decision")
        if decision not in REVIEW_DECISIONS:
            errors.append(f"decision must be one of: {', '.join(REVIEW_DECISIONS)}")
        summary = str(args.get("summary") or "").strip()
        if not summary:
            errors.append("summary must be a nonempty overall rationale")
        assessments = args.get("assessments")
        clean_rows: list[dict[str, Any]] = []
        if not isinstance(assessments, list) or not assessments:
            errors.append("assessments must be a nonempty list covering every dimension")
        else:
            seen: set[str] = set()
            for idx, row in enumerate(assessments):
                if not isinstance(row, dict):
                    errors.append(f"assessments[{idx}] must be an object")
                    continue
                dim = row.get("dimension")
                if dim not in REVIEW_DIMENSIONS:
                    errors.append(
                        f"assessments[{idx}].dimension must be one of: "
                        f"{', '.join(REVIEW_DIMENSIONS)}"
                    )
                    continue
                if dim in seen:
                    errors.append(f"assessments repeats dimension {dim!r}")
                    continue
                seen.add(dim)
                level = row.get("assessment")
                if level not in REVIEW_ASSESSMENTS:
                    errors.append(
                        f"assessments[{idx}].assessment must be one of: "
                        f"{', '.join(REVIEW_ASSESSMENTS)}"
                    )
                    continue
                finding = str(row.get("finding") or "").strip()
                if not finding:
                    errors.append(f"assessments[{idx}].finding must be nonempty")
                    continue
                refs = row.get("evidence_refs", [])
                if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
                    errors.append(f"assessments[{idx}].evidence_refs must be a list of strings")
                    continue
                clean_rows.append(
                    {
                        "dimension": dim,
                        "assessment": level,
                        "finding": finding,
                        "evidence_refs": list(refs),
                        "recommended_action": str(row.get("recommended_action") or ""),
                    }
                )
            missing = [d for d in REVIEW_DIMENSIONS if d not in seen]
            if missing:
                errors.append(f"assessments is missing dimensions: {', '.join(missing)}")
        research_needed = args.get("additional_research_needed")
        if not isinstance(research_needed, bool):
            errors.append("additional_research_needed must be true or false")
            research_needed = False
        research_gap = str(args.get("research_gap") or "").strip()
        if research_needed and not research_gap:
            errors.append(
                "research_gap must name the consequential uncertainty when research is requested"
            )
        if decision == "pass":
            if research_needed:
                errors.append("pass cannot be combined with a research request")
            if any(r["assessment"] == "critical_issue" for r in clean_rows):
                errors.append("pass is not allowed while any dimension is a critical_issue")
        if errors:
            return errors, None
        review = {
            "review_id": f"review_{len(self.reviews) + 1:03d}",
            "candidate_id": CANDIDATE_ID,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "decision": decision,
            "assessments": clean_rows,
            "additional_research_needed": research_needed,
            "research_gap": research_gap,
            "summary": summary,
            "research_permitted": bool(research_permitted and research_needed),
        }
        return [], review

    def apply_review(self, review: dict[str, Any]) -> str:
        """Record a valid review and route the next phase."""
        self.reviews.append(review)
        if review["research_permitted"]:
            self.research_focus = review["research_gap"]
            self.phase = PHASE_RESEARCH
        elif review["decision"] == "pass" or (
            review["decision"] == "unresolved" and honest_nonready(self.payload or {})
        ):
            self.phase = PHASE_FINALIZE
        else:
            self.phase = PHASE_REVISION
        self.events.append(
            {
                "event": "review",
                "review_id": review["review_id"],
                "revision": review["revision"],
                "decision": review["decision"],
                "research_requested": review["additional_research_needed"],
                "research_permitted": review["research_permitted"],
                "next_phase": self.phase,
            }
        )
        return self.phase

    def finish_block_reason(self, args: dict[str, Any]) -> str | None:
        if set(args.keys()) != {"candidate_id", "revision"}:
            return (
                "finish_campaign takes only candidate_id and revision; the seed was "
                "stored by draft_campaign"
            )
        ref_error = self.check_reference(args)
        if ref_error:
            return ref_error
        review = self.latest_review()
        if review is None:
            return f"revision {self.revision} has no quality review yet; call submit_quality_review"
        if review["research_permitted"]:
            return "a research request is pending for this revision; investigate and draft again"
        if review["decision"] == "pass":
            return None
        if review["decision"] == "unresolved" and honest_nonready(self.payload or {}):
            return None
        if review["decision"] == "unresolved":
            return (
                "an unresolved review never authorizes ready; revise the candidate or "
                "submit it as incomplete_budget or blocked"
            )
        return (
            f"revision {self.revision} was not approved "
            f"(decision {review['decision']!r}); revise it"
        )

    def record_finalize_failure(self, errors: list[str]) -> None:
        self.last_errors = list(errors)
        self.phase = PHASE_REVISION
        self.events.append(
            {"event": "finalize_failed", "revision": self.revision, "error_count": len(errors)}
        )

    def binding(self) -> dict[str, Any]:
        """Host metadata that ties the finalized seed to the review that approved it.

        The full reviewed record is embedded and digested so an offline verifier can
        recompute the digest and check that its revision, review_id and decision match the
        finalized binding fields.
        """
        review = copy.deepcopy(self.latest_review() or {})
        return {
            "marker": GATE_MARKER,
            "candidate_id": CANDIDATE_ID,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "review_id": review.get("review_id"),
            "decision": review.get("decision"),
            "planner_brief_sha256": self.brief_sha256,
            "review": review,
            "review_sha256": review_record_sha256(review),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "marker": GATE_MARKER,
            "phase": self.phase,
            "ordinary_turns": self.ordinary_turns,
            "tail_turns": self.tail_turns,
            "total_turns": self.total_turns,
            "candidate_id": CANDIDATE_ID,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "planner_brief_sha256": self.brief_sha256,
            "candidate": copy.deepcopy(self.payload),
            "reviews": copy.deepcopy(self.reviews),
            "research_focus": self.research_focus,
            "read_only_calls": self.read_only_calls,
            "last_errors": list(self.last_errors),
            "events": copy.deepcopy(self.events),
        }
