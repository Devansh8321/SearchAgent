"""V3-A: sequential campaign supervisor with mocked research handoffs.

Locked tool surface (three tools):
  conduct_research(brief)       — awaited; return value is the automatic handoff
  search_campaign_evidence(...) — optional historical passage lookup
  finish_campaign(...)          — supervisor-authored seed (structural check in A)

Host/tool-dispatch guarantees sequential execution and budgets. The system prompt
guides research *decisions*, not synchronization ("wait until research finishes").

Frozen conduct_research envelope (stable for V3-B+):

  completed: run_id, status="completed", brief,
             findings[{claim,source_id,quote}],
             sources_fetched, usage, runs_used, runs_remaining
  failed:    run_id, status="failed", brief, error{kind,message},
             sources_fetched, usage, runs_used, runs_remaining
  (No unresolved_questions — gaps are supervisor-owned.)

finish_campaign in V3-A accepts a structured payload and stops the loop.
Cross-run quote verification is V3-D.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .agent import ResearchError
from .campaign import CampaignCatalog
from .finish import (
    FINISH_SCHEMA_LEGACY,
    finish_schema_for_mode,
    validate_finish_payload,
    verify_cross_run_probes,
    verify_cross_run_sources_with_metadata,
)
from .llm import chat_completions_create
from .planner import (
    build_requirement_inventory,
    canonical_charter_sha256,
    validate_planner_brief,
)
from .probes import ExecutionError, ExecutionResolver
from .quality_gate import (
    CANDIDATE_ID,
    DRAFT_TOOL,
    FINISH_TOOL,
    PHASE_FINALIZE,
    PHASE_RESEARCH,
    PHASE_REVISION,
    READ_ONLY_CALL_CAP,
    READ_ONLY_TOOLS,
    RESEARCH_TOOL,
    REVIEW_ASSESSMENTS,
    REVIEW_DECISIONS,
    REVIEW_DIMENSIONS,
    REVIEW_TOOL,
    STATE_CHANGING_TOOLS,
    QualityGate,
    structural_errors,
)
from .run_meta import (
    is_v5_contract,
    normalize_contract_version,
    output_contract_version,
)
from .sources import SourceError

ConductResearch = Callable[[str], dict[str, Any]]

# Back-compat alias for imports/tests that still reference FINISH_SCHEMA.
FINISH_SCHEMA = FINISH_SCHEMA_LEGACY


def _finish_payload_problem(
    code: str, *, mode: str = "legacy", contract_version: str = "v4"
) -> dict[str, Any]:
    """Distinct host feedback for empty or output-truncated finish_campaign calls.

    These calls never reach schema validation, so the reply names the required
    fields directly instead of reporting a long list of "missing" errors.
    """
    norm = normalize_contract_version(contract_version)
    schema = finish_schema_for_mode(mode, contract_version=norm)
    fields = ", ".join(str(f) for f in (schema.get("required") or []))
    if code == EMPTY_FINISH_PAYLOAD:
        message = (
            "finish_campaign arguments were empty ({}). Send one complete JSON object "
            f"with all required fields: {fields}."
        )
    else:
        message = (
            "finish_campaign output was cut off at the model output token limit "
            "(finish_reason=length), so its arguments are incomplete. Resend one complete, "
            f"JSON object with all required fields: {fields}. Shorter prose can help it "
            "fit under the output ceiling; there is no fixed length limit."
        )
    return {"ok": False, "error_code": code, "errors": [message]}


def _malformed_supervisor_tool_args(
    tool_name: str, *, mode: str = "legacy", contract_version: str = "v4"
) -> dict[str, Any]:
    """Host feedback when a supervisor tool call's arguments are not valid JSON."""
    norm = normalize_contract_version(contract_version)
    if tool_name == "finish_campaign":
        schema = finish_schema_for_mode(mode, contract_version=norm)
        req = list(schema.get("required") or [])
        required_fields = (
            ", ".join(req[:-1]) + f", and {req[-1]}" if len(req) > 1 else ", ".join(req)
        )
        return {
            "ok": False,
            "error": (
                "Invalid finish_campaign arguments. Provide one valid JSON object "
                f"containing: {required_fields}. Follow the finish_campaign tool "
                "schema. Reduce output size if generation was truncated."
            ),
        }
    examples = {
        "conduct_research": {
            "brief": "Concrete investigation brief for one research run."
        },
        "search_campaign_evidence": {
            "query": "keywords from prior runs",
            "top_k": 5,
        },
        "get_research_record": {
            "run_id": "run-abc123",
            "record_type": "execution",
            "record_id": "exec_000001",
        },
        "list_research_records": {
            "record_type": "execution",
            "limit": 20,
        },
    }
    example = examples.get(tool_name)
    reply: dict[str, Any] = {
        "ok": False,
        "error": (
            "tool arguments must be one complete JSON object "
            "(not truncated, not a bare string, not multiple top-level values)"
        ),
        "recovery": (
            f"Retry {tool_name} with one complete JSON object matching that tool's parameters."
        ),
    }
    if example is not None:
        reply["example"] = example
        reply["recovery"] = (
            f"Retry {tool_name} with one complete JSON object like the example. "
            "Do not emit a truncated payload."
        )
    return reply

SUPERVISOR_SYSTEM = """ROLE
You direct a research campaign for a downstream terminal-task Author Agent.
Treat the supplied planner specification (or legacy objective) as the governing
charter. Your researchers conduct bounded investigations; you decide how to
combine and extend them and author one coherent final research handoff.
You never write instruction.md, environment layout, solution, tests,
Dockerfiles, or verifier logic.

PLANNING
Preserve all mandatory mechanisms and constraints when a planner charter is
supplied. Research questions are directions to explore, not a fixed sequence
of calls. Requested materials indicate what evidence or resources may be
needed. Evaluate plausible candidate systems or cases for relevance, evidence,
constraints, and constructibility. Do not require an actual reported bug when
a supported faithful reduction is appropriate; label a proposed fault or
synthetic fixture as a design proposal, never a discovered real incident.
Do not repeat broad research briefs without explaining what new evidence is
needed for constructibility.

TOOLS
- conduct_research(brief): run one investigation; the tool response includes
  findings, investigation_summary or failure, plus remaining budget.
- search_campaign_evidence(query): optional — read stored campaign passages when
  findings need source-level context. Not live web search.
- finish_campaign(...): submit your authored seed when READY or budget is exhausted.

DELEGATION AND REVIEW
After each handoff, assess what is established, what material was inspected,
and what gaps matter to the charter. Form the next targeted brief around a
specific question, mechanism, material or feasibility uncertainty. Carry
forward relevant prior leads and encourage historical evidence retrieval
when it helps; ask for fresh verification when necessary. Seek repository
inspection or bounded probes where they resolve meaningful uncertainty.
Scope each delegated investigation around a consequential uncertainty
in the planner charter. Specify the outcome to establish and relevant
constraints, rather than an exhaustive list of repositories, files,
experiments or observations to collect. Encourage code inspection and
bounded feasibility probes when they add decisive evidence, but do not
ask the researcher to implement substantial task components or continue
probing after the question is answered. A useful, well-grounded subset
is preferable to exhaustive coverage of every related framework.
If a candidate fails a mandatory constraint, investigate alternatives or
report the limitation rather than silently weakening the charter. Do not
dictate the expected conclusion. Reuse earlier research rather than
rediscovering it. Use search_campaign_evidence when original passages
would materially improve your decision, not automatically after each run.

GROUNDED SYNTHESIS
Prefer one concrete technical problem in an identifiable system,
repository, or demonstrated shared mechanism. Preserve the product,
version, environment, and failure conditions supported by each source.
Evidence about one product does not establish the same behavior in
another. Combine findings across systems only when the sources
support that relationship, or explicitly preserve their distinct
contexts without asserting a shared failure. Before finalizing, make
sure each material claim is supported by evidence applicable to it.
Narrow, qualify, or omit unsupported details rather than generalize.

SYNTHESIS AND HANDOFF
Preserve the applicable system, version, environment and triggering
conditions of evidence. Distinguish established facts, supplied
requirements, proposed construction choices, and estimates. Describe the
professional goal, initial state, substantive difficulty, dependent work
and independently observable completion conditions when finishing; leave
implementation, solver instructions, solutions and verifiers to the Author
Agent. Do not claim files have been acquired or inspected unless that is
established. Supervisor notes are not evidence; quotes must resolve to
preserved sources.

COMPLETION
Assess coverage of required mechanisms and constraints, relevant research
questions and requested materials when a planner charter is present. Finish
when there is a coherent, adequately grounded and plausibly constructible
candidate meeting mandatory requirements. Do not require every optional
question to be answered or all conceivable related material to be found.
Do not mark READY with unresolved essential evidence or material gaps.
When budget is exhausted, return the strongest defensible draft and concrete
limitations. Use ready if the last investigation established readiness;
otherwise use incomplete_budget or blocked as appropriate. Never invent
missing facts. Confidence is qualitative sufficiency, not a probability.
"""

SUPERVISOR_SYSTEM_V5 = """ROLE
You direct bounded technical research and synthesize one concrete, grounded,
constructible task seed for a downstream Author Agent. Preserve the frozen
planner charter and host requirement inventory without weakening mandatory
mechanisms or constraints. You do not implement the final task, reference
solution, tests, Dockerfiles, or verifier logic.

TOOLS AND RECOVERY
- conduct_research(brief): run one sequential bounded investigation; returns
  accepted findings, local_probes, investigation_summary (or failure), plus
  bounded source/execution leads and remaining budget.
- search_campaign_evidence(query): lexical/semantic search over stored campaign
  source passages (not live web).
- list_research_records(run_id?, record_type?, limit?, offset?): bounded
  discovery of authorized source and execution IDs across runs, including
  failed investigations.
- get_research_record(run_id, record_type, record_id, ...): exact bounded lookup
  of a stored source or Bash execution record before citing it. Never treat a
  short lead preview alone as proof.
- draft_campaign(...): persist the complete 18-field V5 author-ready seed as the
  current candidate revision. The host then moves to a quality review turn.
- submit_quality_review(...): after a draft, critically assess that exact
  revision. Only available in the review turn.
- finish_campaign(candidate_id, revision): finalize a persisted candidate revision
  that has an eligible review. It takes no seed fields.

Phases advance by host-enforced transitions: research -> draft_campaign ->
submit_quality_review -> (revision | finalize). Only the tools for the current
phase are available. Make at most one phase-changing call per response; a draft,
review, or finish cannot be combined with research or with each other in one
response.

PROGRESSIVE RESEARCH DELEGATION
Treat available research attempts as an opportunity to progressively deepen
investigation and improve the technical task, not simply as a ceiling on
collecting enough citations.

Use the initial investigation to discover authentic mechanisms, relevant
sources, promising task directions and consequential uncertainties. Scope it
so that later investigations can build on its findings rather than merely
repeat a broad survey.

After every handoff, assess what was established, what remains a hypothesis
or proposed design, which uncertainties matter to the task, and which
additional investigation could change or strengthen the design. Look for
missing causal links, competing explanations, weak or contradictory evidence,
unexplored technical interactions, material/runtime feasibility and weaknesses
in the proposed independent acceptance strategy.

For substantial technical tasks, favor a focused follow-up investigation
following broad discovery if it can deepen the central mechanism, distinguish
plausible explanations, establish consequential behavior, or strengthen the
verification and construction plan. A single investigation can be sufficient,
but consider the concrete value of another investigation before drafting.
Topic coverage alone is not evidence of sufficient task understanding.

Build subsequent briefs from established findings and unresolved questions.
Specify what observation, comparison, source or analysis would resolve the
uncertainty; tell the researcher which prior records to reuse. Delegate
complementary investigations, not repeated searches for supporting citations.
Use existing records first when they can answer the question directly.

Do not exhaust attempts mechanically. Stop when remaining research is
unlikely to materially improve the seed, when uncertainty belongs to normal
author-stage implementation, or when the host budget requires drafting.
Explain why the consequential prerequisites are adequately grounded, or
preserve the unresolved gaps honestly. Do not weaken the frozen charter.

Do not combine observations from incompatible sandbox environments as if
from one configuration. Exclude benchmark-instance answers from independent
task construction; distinguish authentic technical evidence from contaminated
material. Report contradictions; revise or investigate them rather than
rationalizing them away.

Follow-up brief pattern for conduct_research(brief):
  Prior established findings: [specific claims and record refs].
  Unresolved question: [one consequential uncertainty or connected questions].
  Why it matters: [decision about the proposed task].
  Investigation: [discriminating observations, experiments or source comparisons].
  Reuse: [prior run IDs / records].
  Return: exact observations, alternative explanations and limitations; do not
  implement the downstream task.

QUALITY REVIEW AND REVISION
A draft is not final. In the review turn you receive the exact saved candidate
and must judge its technical premise, evidence applicability and source
independence, solver work, public solvability and disclosure, independent
verification, material/runtime consistency and readiness. Approve (pass) only
when these are adequately supported or the candidate is an honest nonready
handoff. Use revise to request a specific revision, unresolved when a problem
cannot be fixed with existing evidence, and additional research only for one
consequential, specific uncertainty. Every revision needs its own review.

AUTHOR-READY SYNTHESIS
Design one concrete, grounded task consistent with the frozen charter. Internal
blueprint fields describe the technical mechanism, intended failure or
challenge, and construction plan. Verify that the initial conditions and
triggering operations actually imply the stated observable behavior, or that
the proposed input/output relationship is coherent. Distinguish documented
facts, observed results, and hypothetical designs.
- seed: domain, title, problem, and a coherent public draft_instruction
  (scenario, provided materials, writable edit scope, restrictions, expected
  work, deliverables, public success conditions). Verify that draft_instruction
  and solver_visible materials together provide a solvable public assignment
  without exposing intended discoveries, private answers, or unnecessarily
  targeted solution material; review their combined disclosure.
- task_blueprint: authentic professional_goal, proposed initial_state (clearly
  described as a proposed construction until built), substantive difficulty_crux,
  dependent_work (the SOLVER's meaningful dependent operations and reasoning
  milestones, not Author Agent construction steps), deliverables (solver output,
  not author workspace inventory), independent acceptance_evidence (trusted
  execution/inspection, discriminating and held-out cases, invariants — never
  solver self-report or format checks alone; distinguish provisional tolerances
  and estimates from measured results), material_kind, material_rationale, and
  private_answer_materials descriptions (not completed solutions).
- materials: canonical inventory with stable material_id slugs, origins, and
  explicit visibility (solver_visible, author_only, verifier_only). Keep
  artifacts=[] prior to V5D and explain material disposition in artifact_gap.
- resource_proposal, runtime_dependencies, required_tools: justified target
  proposals; distinguish observed research sandbox limits from proposed target
  allocations and unverified target installability.
- pitfalls, author_next_steps (implementation, fixture creation, calibration,
  private reference generation, and final validation; identify any remaining
  research prerequisites separately), limitations, open_gaps (blocking vs
  nonblocking).
Ensure initial state, materials, dependencies, public instructions,
deliverables, and acceptance conditions describe the same constructible task.
Do not add arbitrary difficulty or prescribe the exact solver implementation.

COVERAGE AND READINESS
Account for every frozen requirement_ref with an honest status and basis
(evidence, local_probe, design, estimate, supplied, mixed, none). Distinguish
documented facts, execution observations, planner requirements, design choices,
and estimates. A design choice cannot establish empirical installability; an
estimate cannot masquerade as measurement.
Before submitting ready, check central technical consistency, source
independence, public solvability and disclosure, meaningful solver work,
independent acceptance, and material/runtime coherence. Resolve essential
contradictions; do not confuse valid provenance or populated coverage with
semantic sufficiency. Nonessential uncertainty and normal author-stage
implementation/calibration may remain. Preserve mandatory charter obligations
and submit status='incomplete_budget' or 'blocked' with concrete open_gaps
when essential prerequisites remain unresolved.

OUTPUT SIZE
draft_campaign is one JSON object generated under a model output ceiling. There
is no fixed length limit on your submission. Concise assessments and rationale,
and avoiding repeated evidence text, help the object fit under that ceiling. A
call cut off at the ceiling is rejected; the last valid draft is kept, and you
must resend one complete object as a new draft.
"""

# Host-injected quality review instruction. The exact candidate JSON is appended
# after this text in the review turn.
SUPERVISOR_QUALITY_REVIEW = """QUALITY REVIEW - CURRENT SAVED CANDIDATE
Critically assess this exact candidate. Do not assume schema compatibility or
verified provenance means technical correctness. Identify consequential issues
using specific field paths and relevant observations.

Review the actual causal/input-output premise, evidence applicability and source
independence; meaningful dependent solver work; public solvability and combined
disclosure across draft_instruction and solver-visible materials; independent
verification including discriminating behaviors; material/runtime consistency
and readiness under the frozen charter.

Compare the proposed mechanism with what the recorded probes actually did,
including counterexamples. Distinguish a supported design from a measurement.
Check that the public task does not state an intended discovery or patch that
the solver is expected to infer. Acknowledge what is already sound.

If the draft can be improved by revision using existing evidence, request it. If
a consequential unresolved technical question warrants another investigation,
state the question, the discriminating observation and its value in
research_gap. The host decides whether another research attempt is permitted.
Do not turn ordinary Author Agent construction/calibration into research
prerequisites. Do not add arbitrary complexity or invent evidence.

Call submit_quality_review with candidate_id, revision, decision (pass, revise,
or unresolved), one assessment for each of the six dimensions
(causal_and_evidence, source_independence, solver_work,
public_solvability_leakage, verification_constructibility,
readiness_and_research_efficiency), additional_research_needed with research_gap
when true, and an overall summary. Approve only when the technical premise and
construction/verification strategy are adequately supported, or the candidate is
an honest nonready handoff.
"""

MODEL_TIMEOUT_SECONDS = 120
FORCED_FINALIZE_TURNS = 3  # 1 initial submission + up to 2 correction attempts
# V5 supervisor completion ceiling. Verified honored by the secondary endpoint
# (a 16000 cap produced 15k completion tokens); the provider default is 8192,
# which truncated large finish_campaign payloads.
SUPERVISOR_MAX_OUTPUT_TOKENS = 16000
# Extra forced-finalization turns granted for empty or truncated V5 finish calls.
MAX_EMPTY_FINISH_REPAIR_TURNS = 2
EMPTY_FINISH_PAYLOAD = "EMPTY_FINISH_PAYLOAD"
OUTPUT_TRUNCATED = "OUTPUT_TRUNCATED"


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def supervisor_tools(
    *, mode: str = "legacy", contract_version: str = "v4"
) -> list[dict[str, Any]]:
    """Supervisor tools. V4 exposes 3 tools; V5 adds exact lookup & bounded discovery."""
    norm = normalize_contract_version(contract_version)
    v5_mode = is_v5_contract(norm)
    schema = finish_schema_for_mode(mode, contract_version=norm)
    finish_props = {
        key: schema["properties"][key] for key in schema["required"] if key in schema["properties"]
    }
    finish_desc = (
        "Submit the supervisor-authored final research handoff using evidence across "
        "research runs. Include domain/problem, cited evidence, status, confidence and "
        "open_gaps."
    )
    if norm == "v5":
        finish_desc = (
            "Submit the consolidated V5 author-ready task seed using authorized campaign "
            "sources and execution probes. Account for every frozen requirement in "
            "requirement_coverage with status and basis, declare canonical materials with "
            "visibility, specify task_blueprint (with solver dependent_work and "
            "independent acceptance_evidence), solvable non-leaking seed.draft_instruction, "
            "resource_proposal, runtime_dependencies, required_tools, pitfalls, "
            "author_next_steps (author construction/calibration work), limitations, and "
            "open_gaps (blocking vs nonblocking). Never invent citations or probes."
        )
    elif mode == "planner":
        finish_desc += (
            " Also include requirement_coverage, materials, and construction_direction"
            + (" (plus local_probes)." if v5_mode else ".")
            + " Use ready only when mandatory mechanisms/constraints are supported and at "
            "least one primary material is referenced; otherwise incomplete_budget or "
            "blocked. Never invent missing technical facts."
        )
    else:
        finish_desc += (
            " Use ready when READY; incomplete_budget at the attempt ceiling; blocked when "
            "further progress is obstructed. Never invent missing technical facts."
        )
    tools = [
        _tool(
            "conduct_research",
            "Run one bounded evidence-collection investigation for the current campaign. "
            "Supply a focused brief: what needs evidence, relevant prior findings, and "
            "which uncertainties to resolve. Returns verified findings, investigation_"
            "summary or a structured failure, plus remaining research budget. Nudge "
            "historical search_evidence in the brief when prior campaign sources matter.",
            {"brief": {"type": "string"}},
            ["brief"],
        ),
        _tool(
            "search_campaign_evidence",
            "Search source passages previously fetched within the current campaign. Use "
            "when returned findings are incomplete, conflicting, or need source-level "
            "context before another investigation or the final seed. Returns passage text, "
            "run/source refs, line ranges and capture timestamps. Stored evidence only — "
            "not live web. Optional during normal progress.",
            {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            ["query"],
        ),
    ]
    if v5_mode:
        tools.extend(
            [
                _tool(
                    "get_research_record",
                    "Exact bounded lookup of one authorized campaign source or Bash execution "
                    "record by (run_id, record_type, record_id), including records from failed "
                    "research runs. Use to inspect exact command output or source text before "
                    "citing in finish_campaign.",
                    {
                        "run_id": {"type": "string"},
                        "record_type": {"type": "string", "enum": ["source", "execution"]},
                        "record_id": {"type": "string"},
                        "segment_index": {"type": "integer", "minimum": 0},
                        "offset": {"type": "integer", "minimum": 0},
                        "max_chars": {"type": "integer", "minimum": 100, "maximum": 24000},
                    },
                    ["run_id", "record_type", "record_id"],
                ),
                _tool(
                    "list_research_records",
                    "List authorized source and execution record IDs in this campaign with "
                    "bounded previews and pagination. Use to discover recoverable IDs from "
                    "prior or failed research runs before calling get_research_record.",
                    {
                        "run_id": {"type": "string"},
                        "record_type": {"type": "string", "enum": ["source", "execution"]},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                        "offset": {"type": "integer", "minimum": 0},
                    },
                    [],
                ),
            ]
        )
    if norm == "v5":
        # Full V5: the seed is persisted by draft_campaign; finish references it.
        tools.append(
            _tool(
                "draft_campaign",
                "Persist the complete 18-field V5 author-ready seed as the current "
                "candidate revision. Validates structure and returns candidate_id, "
                "revision and fingerprint. The next turn is a host-injected quality "
                "review of this exact revision. Never invent citations or probes.",
                finish_props,
                list(schema["required"]),
            )
        )
        tools.append(
            _tool(
                "submit_quality_review",
                "Submit the critical quality review of the saved candidate revision. "
                "Decision pass approves finalization; revise requests a new draft; "
                "unresolved means the problem needs an honest nonready handoff. "
                "Assess all six dimensions. Request research only with a specific "
                "research_gap.",
                {
                    "candidate_id": {"type": "string"},
                    "revision": {"type": "integer", "minimum": 1},
                    "decision": {"type": "string", "enum": list(REVIEW_DECISIONS)},
                    "assessments": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "dimension": {
                                    "type": "string",
                                    "enum": list(REVIEW_DIMENSIONS),
                                },
                                "assessment": {
                                    "type": "string",
                                    "enum": list(REVIEW_ASSESSMENTS),
                                },
                                "finding": {"type": "string"},
                                "evidence_refs": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "recommended_action": {"type": "string"},
                            },
                            "required": ["dimension", "assessment", "finding"],
                        },
                    },
                    "additional_research_needed": {"type": "boolean"},
                    "research_gap": {"type": "string"},
                    "summary": {"type": "string"},
                },
                [
                    "candidate_id",
                    "revision",
                    "decision",
                    "assessments",
                    "additional_research_needed",
                    "summary",
                ],
            )
        )
        tools.append(
            _tool(
                "finish_campaign",
                "Finalize the persisted candidate revision named by candidate_id and "
                "revision. Allowed only after an eligible quality review of that exact "
                "revision. Takes no seed fields; the host validates and returns the "
                "final result.",
                {
                    "candidate_id": {"type": "string"},
                    "revision": {"type": "integer", "minimum": 1},
                },
                ["candidate_id", "revision"],
            )
        )
        return tools
    tools.append(
        _tool(
            "finish_campaign",
            finish_desc,
            finish_props,
            list(schema["required"]),
        )
    )
    return tools


class SupervisorState:
    """Compact cross-run planning record (not citable evidence)."""

    def __init__(
        self,
        *,
        campaign_id: str,
        objective: str,
        attempts_max: int,
        charter: dict[str, Any] | None = None,
        contract_version: str = "v4",
    ) -> None:
        self.campaign_id = campaign_id
        self.objective = objective
        self.charter = charter
        self.mode = "planner" if charter is not None else "legacy"
        self.contract_version = normalize_contract_version(contract_version)
        self.attempts_max = attempts_max
        self.attempts_used = 0
        self.candidate_direction: str | None = None
        self.supporting_refs: list[dict[str, str]] = []
        self.open_gaps: list[str] = []
        self.next_focus: str | None = None
        self.assessment: str = "not_started"
        self.briefs: list[str] = []
        self.run_envelopes: list[dict[str, Any]] = []
        self.finished: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "campaign_id": self.campaign_id,
            "objective": self.objective,
            "mode": self.mode,
            "contract_version": self.contract_version,
            "candidate_direction": self.candidate_direction,
            "supporting_refs": list(self.supporting_refs),
            "open_gaps": list(self.open_gaps),
            "next_focus": self.next_focus,
            "attempts_used": self.attempts_used,
            "attempts_max": self.attempts_max,
            "assessment": self.assessment,
            "briefs": list(self.briefs),
            "run_envelopes": list(self.run_envelopes),
            "finished": self.finished,
        }
        if self.charter is not None:
            data["charter"] = self.charter
        return data

    def update_from_envelope(self, envelope: dict[str, Any]) -> None:
        self.attempts_used += 1
        self.briefs.append(str(envelope.get("brief") or ""))
        self.run_envelopes.append(envelope)
        findings = envelope.get("findings") or []
        probes = envelope.get("local_probes") or []
        for item in findings:
            if not isinstance(item, dict):
                continue
            ref = {
                "run_id": str(envelope.get("run_id") or ""),
                "source_id": str(item.get("source_id") or ""),
            }
            if ref["run_id"] and ref["source_id"] and ref not in self.supporting_refs:
                self.supporting_refs.append(ref)
        if findings:
            claim0 = str(findings[0].get("claim") or "")
            if claim0:
                self.candidate_direction = claim0
            self.assessment = "partial"
        elif probes:
            claim0 = str(probes[0].get("claim") or "")
            if claim0:
                self.candidate_direction = claim0
            self.assessment = "partial"
        elif envelope.get("status") == "failed":
            self.assessment = "failed_run"
        if self.attempts_used >= self.attempts_max:
            self.assessment = "budget_exhausted"

    def snapshot_for_model(self) -> dict[str, Any]:
        data = self.to_dict()
        data.pop("run_envelopes", None)
        recent: list[dict[str, Any]] = []
        for env in self.run_envelopes[-5:]:
            row: dict[str, Any] = {
                "run_id": env.get("run_id"),
                "status": env.get("status"),
                "brief": env.get("brief"),
                "findings": env.get("findings") or [],
                "investigation_summary": env.get("investigation_summary"),
                "error": env.get("error"),
            }
            if is_v5_contract(self.contract_version):
                row["local_probes"] = env.get("local_probes") or []
                row["executions_recorded"] = env.get("executions_recorded") or []
                row["sources_fetched"] = env.get("sources_fetched") or []
            recent.append(row)
        data["recent_runs"] = recent
        data["runs_used"] = self.attempts_used
        data["runs_remaining"] = max(0, self.attempts_max - self.attempts_used)
        return data

    def with_budget(self, envelope: dict[str, Any]) -> dict[str, Any]:
        """Attach host budget so the tool response is a complete automatic handoff."""
        out = dict(envelope)
        out["runs_used"] = self.attempts_used
        out["runs_remaining"] = max(0, self.attempts_max - self.attempts_used)
        return out


def run_supervisor(
    objective: str | None = None,
    *,
    campaign_id: str,
    model: str,
    client: Any,
    conduct_research: ConductResearch,
    charter: dict[str, Any] | None = None,
    max_research_runs: int = 4,
    max_supervisor_turns: int = 24,
    checkpoint_path: Path | None = None,
    provider_log_dir: Path | None = None,
    search_evidence_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
    force_finish_on_budget: bool = True,
    campaigns_dir: Path | None = None,
    contract_version: str = "v4",
    get_record_fn: Callable[..., dict[str, Any]] | None = None,
    list_records_fn: Callable[..., dict[str, Any]] | None = None,
    execution_resolver: ExecutionResolver | None = None,
    policy_overrides: dict[str, dict[str, Any]] | None = None,
    target_environment_policy: dict[str, Any] | None = None,
    return_unvalidated_on_exhaustion: bool = False,
    review_tail_turns: int = 8,
) -> dict[str, Any]:
    """Run the supervisor loop. ``conduct_research`` is injected (mocked in V3-A).

    Full V5 (``contract_version='v5'``): ``max_supervisor_turns`` is the ordinary
    investigation/drafting allowance; ``review_tail_turns`` is a protected tail for
    draft -> quality review -> finalize (and bounded revision). Research is never
    started inside the tail. Finalization takes ``candidate_id``/``revision`` only.

    Pass either a legacy string ``objective`` or a validated V4/V5 ``charter``
    (condensed Issue #1 planner brief). Do not pass both conflicting contracts;
    when ``charter`` is set it is authoritative and ``objective`` defaults to
    ``search_goal``.

    ``campaigns_dir`` enables host cross-run citation/probe checks on finish.
    In V5 modes (``contract_version='v5a'`` or ``'v5'``), trusted storage
    (``campaigns_dir`` or an explicit ``execution_resolver`` in tests) is required
    so provenance validation fails closed.

    Provider turn logs go under ``provider_log_dir`` as ``supervisor_TTTT.json``.
    When omitted and ``checkpoint_path`` is set, defaults to
    ``checkpoint_path.parent / "provider"``.
    """
    norm_version = normalize_contract_version(contract_version)
    v5_mode = is_v5_contract(norm_version)
    if v5_mode and campaigns_dir is None and execution_resolver is None:
        raise ValueError(
            "V5 supervisor requires campaigns_dir (or an explicit execution_resolver "
            "in tests) for fail-closed provenance verification"
        )
    validated_charter: dict[str, Any] | None = None
    charter_sha256: str | None = None
    requirement_inventory: list[dict[str, Any]] | None = None
    if charter is not None:
        validated_charter = validate_planner_brief(charter)
        if objective is None:
            objective = str(validated_charter["search_goal"])
        if norm_version == "v5":
            charter_sha256 = canonical_charter_sha256(validated_charter)
            requirement_inventory = build_requirement_inventory(
                validated_charter, policy_overrides=policy_overrides
            )
    elif objective is None:
        raise ValueError("run_supervisor requires objective or charter")
    objective = str(objective)

    state = SupervisorState(
        campaign_id=campaign_id,
        objective=objective,
        attempts_max=max_research_runs,
        charter=validated_charter,
        contract_version=norm_version,
    )
    gate: QualityGate | None = None
    if norm_version == "v5":
        gate = QualityGate(
            ordinary_turns=max_supervisor_turns,
            tail_turns=review_tail_turns,
            attempts_max=max_research_runs,
        )
    if norm_version == "v5" and checkpoint_path and Path(checkpoint_path).is_file():
        # Full-V5 candidate, review and phase state is not restorable from a
        # checkpoint yet; refuse rather than allow a silent bypass of the gate.
        raise ValueError(
            "full-V5 checkpoint resume is not supported (draft/review state is not "
            "restorable); use a fresh campaign_id"
        )
    if checkpoint_path and Path(checkpoint_path).is_file():
        prior = json.loads(Path(checkpoint_path).read_text())
        prior_id = str(prior.get("campaign_id") or "")
        if prior_id and prior_id != campaign_id:
            raise ValueError(
                f"checkpoint campaign_id {prior_id!r} does not match {campaign_id!r}"
            )
        prior_version = normalize_contract_version(prior.get("contract_version") or "v4")
        if prior_version != norm_version:
            raise ValueError(
                f"checkpoint contract_version {prior_version!r} does not match {norm_version!r}"
            )
        prior_charter_sha = prior.get("charter_sha256")
        if charter_sha256 and prior_charter_sha and prior_charter_sha != charter_sha256:
            raise ValueError("checkpoint charter_sha256 does not match the supplied charter")
        prior_charter = prior.get("charter")
        prior_mode = prior.get("mode") or ("planner" if prior_charter else "legacy")
        if validated_charter is not None:
            if prior_mode == "legacy" and prior.get("objective") and not prior_charter:
                raise ValueError(
                    "checkpoint is a legacy string-objective campaign; cannot resume "
                    "with a planner charter"
                )
            if prior_charter is not None and prior_charter != validated_charter:
                raise ValueError("checkpoint charter does not match the supplied charter")
        elif prior_charter is not None:
            raise ValueError(
                "checkpoint has a planner charter; resume with the same charter"
            )
        state.candidate_direction = prior.get("candidate_direction")
        state.supporting_refs = list(prior.get("supporting_refs") or [])
        state.open_gaps = list(prior.get("open_gaps") or [])
        state.next_focus = prior.get("next_focus")
        state.assessment = prior.get("assessment") or state.assessment
        state.attempts_used = int(prior.get("attempts_used") or 0)
        state.briefs = list(prior.get("briefs") or [])
        state.run_envelopes = list(prior.get("run_envelopes") or [])
        if prior_charter is not None and validated_charter is None:
            # Should be unreachable due to raise above; keep charter authoritative.
            state.charter = prior_charter
            state.mode = "planner"

    if provider_log_dir is None and checkpoint_path is not None:
        provider_log_dir = Path(checkpoint_path).parent / "provider"
    elif provider_log_dir is not None:
        provider_log_dir = Path(provider_log_dir)

    opening: dict[str, Any] = {
        "campaign_id": campaign_id,
        "progress": state.snapshot_for_model(),
        "instruction": (
            "Coordinate evidence collection toward a constructible task seed. "
            "Use conduct_research for gaps; search_campaign_evidence only when "
            "passage context helps; finish_campaign when READY or "
            "runs_remaining is 0."
        ),
    }
    if validated_charter is not None:
        opening["planner_charter"] = validated_charter
        opening["mode"] = "planner"
        if norm_version == "v5" and requirement_inventory is not None:
            opening["charter_sha256"] = charter_sha256
            opening["requirement_inventory"] = requirement_inventory
            opening["instruction"] = (
                "Treat planner_charter and requirement_inventory as the frozen governing "
                "specification for this campaign. Use conduct_research for essential "
                "uncertainties; use search_campaign_evidence, list_research_records, and "
                "get_research_record to inspect authorized sources and execution records. "
                "When ready, or when investigation is complete, call draft_campaign with "
                "the consolidated 18-field V5 author-ready seed. The host then requires a "
                "quality review of that exact revision before finish_campaign(candidate_id, "
                "revision) can finalize it. Investigation and drafting share an ordinary "
                f"allowance of {max_supervisor_turns} turns; a protected tail of "
                f"{review_tail_turns} turns is reserved for review and finalization."
            )
        else:
            opening["instruction"] = (
                "Treat planner_charter as the fixed governing specification for this "
                "campaign. Preserve mandatory mechanisms and constraints. Use "
                "conduct_research for focused investigations; search_campaign_evidence "
                "when passage context helps; finish_campaign when READY or the attempt "
                "budget is exhausted."
            )
    else:
        opening["objective"] = objective
        opening["mode"] = "legacy"

    system_prompt = SUPERVISOR_SYSTEM_V5 if norm_version == "v5" else SUPERVISOR_SYSTEM
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": json.dumps(opening, ensure_ascii=False),
        },
    ]
    usage = {"turns": 0, "prompt_tokens": 0, "completion_tokens": 0}
    finished: dict[str, Any] | None = None
    last_finish_errors: list[str] = []
    # Notices from empty/truncated finish calls; kept apart from real validation
    # errors so a later empty call never replaces the last real draft's errors.
    last_finish_notice: list[str] = []
    last_finish_payload: dict[str, Any] | None = None
    repair_grants_used = 0
    pending_budget_finish = False
    forced_finalize_notified = False
    full_v5 = norm_version == "v5"
    total_turn_limit = max_supervisor_turns + (
        review_tail_turns
        if full_v5
        else (FORCED_FINALIZE_TURNS if force_finish_on_budget else 0)
    )

    def persist() -> None:
        if checkpoint_path is None:
            return
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = state.to_dict()
        if charter_sha256:
            payload["charter_sha256"] = charter_sha256
        if gate is not None:
            payload["quality_gate"] = gate.to_dict()
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    def search_campaign_evidence(query: str, top_k: int = 5) -> dict[str, Any]:
        if search_evidence_fn is not None:
            return {"results": search_evidence_fn(query, top_k)}
        return {
            "results": [],
            "note": "no campaign evidence backend in V3-A (inject search_evidence_fn)",
        }

    def lookup_research_record(args: dict[str, Any]) -> dict[str, Any]:
        run_id_arg = str(args.get("run_id") or "").strip()
        record_type = str(args.get("record_type") or "").strip()
        record_id = str(args.get("record_id") or "").strip()
        if not run_id_arg or not record_type or not record_id:
            return {
                "ok": False,
                "error": "get_research_record requires nonempty run_id, record_type, and record_id",
            }
        seg_idx = int(args.get("segment_index") or 0)
        raw_offset = args.get("offset")
        offset_arg = int(raw_offset) if raw_offset is not None else None
        max_chars = int(args.get("max_chars") or 12_000)
        if get_record_fn is not None:
            return get_record_fn(
                run_id_arg,
                record_type,
                record_id,
                segment_index=seg_idx,
                offset=offset_arg,
                max_chars=max_chars,
            )
        if campaigns_dir is None:
            return {"ok": False, "error": "no campaign record store configured"}
        catalog = CampaignCatalog(Path(campaigns_dir))
        try:
            try:
                rec = catalog.get_research_record(
                    campaign_id,
                    run_id_arg,
                    record_type,
                    record_id,
                    segment_index=seg_idx,
                    offset=offset_arg,
                    max_chars=max_chars,
                )
                return {"ok": True, "record": rec}
            except (SourceError, ExecutionError) as exc:
                return {"ok": False, "error": str(exc)}
        finally:
            catalog.close()

    def list_records(args: dict[str, Any]) -> dict[str, Any]:
        run_id_arg = str(args.get("run_id") or "").strip() or None
        record_type = str(args.get("record_type") or "").strip() or None
        limit = int(args.get("limit") or 25)
        offset_arg = int(args.get("offset") or 0)
        if list_records_fn is not None:
            return list_records_fn(
                run_id=run_id_arg,
                record_type=record_type,
                limit=limit,
                offset=offset_arg,
            )
        if campaigns_dir is None:
            return {"ok": False, "error": "no campaign record store configured"}
        catalog = CampaignCatalog(Path(campaigns_dir))
        try:
            try:
                page = catalog.list_research_records(
                    campaign_id,
                    run_id=run_id_arg,
                    record_type=record_type,
                    limit=limit,
                    offset=offset_arg,
                )
                return {"ok": True, **page}
            except (SourceError, ExecutionError) as exc:
                return {"ok": False, "error": str(exc)}
        finally:
            catalog.close()

    def accept_finish(args: dict[str, Any]) -> dict[str, Any]:
        errors = validate_finish_payload(
            args,
            mode=state.mode,
            charter=state.charter,
            contract_version=norm_version,
            requirement_inventory=requirement_inventory,
            policy_overrides=policy_overrides,
        )
        if errors:
            return {"ok": False, "errors": errors}
        authorized = {
            str(env.get("run_id") or "")
            for env in state.run_envelopes
            if env.get("run_id")
        }
        verified_sources: list[dict[str, Any]] = []
        has_sources_to_verify = bool(args.get("evidence")) or (
            norm_version != "v5" and bool(args.get("materials"))
        )
        if has_sources_to_verify:
            if campaigns_dir is not None:
                verified_sources, cite_errors = verify_cross_run_sources_with_metadata(
                    args,
                    campaign_id=campaign_id,
                    campaigns_dir=Path(campaigns_dir),
                    authorized_run_ids=authorized,
                    verify_v4_materials=(norm_version != "v5"),
                    enforce_quote_length=not v5_mode,
                )
                if cite_errors:
                    return {"ok": False, "errors": cite_errors}
            elif v5_mode:
                return {
                    "ok": False,
                    "errors": [
                        "Cannot verify evidence citations: trusted campaign storage "
                        "(campaigns_dir) is missing."
                    ],
                }
        verified_probes: list[dict[str, Any]] = []
        if v5_mode and args.get("local_probes"):
            verified_probes, probe_errors = verify_cross_run_probes(
                args,
                campaign_id=campaign_id,
                campaigns_dir=Path(campaigns_dir) if campaigns_dir is not None else None,
                authorized_run_ids=authorized,
                resolve_execution=execution_resolver,
            )
            if probe_errors:
                return {"ok": False, "errors": probe_errors}
        nonlocal finished
        finished = {
            **args,
            "campaign_id": campaign_id,
            "objective": objective,
            "attempts_used": state.attempts_used,
            "mode": state.mode,
        }
        if v5_mode:
            finished["contract_version"] = output_contract_version(norm_version)
            finished["verified_probes"] = verified_probes
        if norm_version == "v5":
            finished["verified_sources"] = verified_sources
            if charter_sha256:
                finished["charter_sha256"] = charter_sha256
            if requirement_inventory is not None:
                finished["requirement_inventory"] = requirement_inventory
            if campaigns_dir is not None:
                cat = CampaignCatalog(Path(campaigns_dir))
                try:
                    research_env = cat.describe_campaign_environments(
                        campaign_id, authorized
                    )
                finally:
                    cat.close()
            else:
                research_env = {
                    "runs": {},
                    "distinct_images": [],
                    "heterogeneous_environments": False,
                }
            finished["research_environment"] = research_env
            finished["target_environment"] = {
                "preflight_status": "not_performed",
                "policy": target_environment_policy,
                "note": "Target preflight is not performed prior to V5D.",
            }
        if state.charter is not None:
            finished["charter"] = state.charter
        state.finished = finished
        state.assessment = str(args.get("status") or "ready")
        persist()
        return {"ok": True, "result": finished}

    def run_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        nonlocal pending_budget_finish
        if name == "search_campaign_evidence":
            query = str(args.get("query") or "")
            top_k = int(args.get("top_k") or 5)
            return {"ok": True, **search_campaign_evidence(query, top_k)}
        if name == "get_research_record" and v5_mode:
            return lookup_research_record(args)
        if name == "list_research_records" and v5_mode:
            return list_records(args)
        if name == "conduct_research":
            if state.attempts_used >= state.attempts_max:
                pending_budget_finish = True
                return {
                    "ok": False,
                    "error": "research attempt budget exhausted; call finish_campaign",
                    "runs_used": state.attempts_used,
                    "runs_remaining": 0,
                }
            brief = str(args.get("brief") or "").strip()
            if not brief:
                return {"ok": False, "error": "brief must be a nonempty string"}
            # Host-owned kickoff context from authoritative supervisor state.
            set_ctx = getattr(conduct_research, "set_kickoff_context", None)
            if callable(set_ctx):
                set_ctx(
                    {
                        "attempts_used": state.attempts_used,
                        "attempts_max": state.attempts_max,
                        "prior_envelopes": list(state.run_envelopes),
                        "library_attached": True,
                    }
                )
            # Awaited handoff: host runs research to completion/failure, then returns.
            envelope = conduct_research(brief)
            state.update_from_envelope(envelope)
            handoff = state.with_budget(envelope)
            if v5_mode:
                # Turns left before forced finalization; research attempts and turns
                # are separate budgets.
                handoff["supervisor_turns_remaining"] = max(
                    0, max_supervisor_turns - usage["turns"]
                )
            if state.attempts_used >= state.attempts_max:
                pending_budget_finish = True
            persist()
            return {"ok": True, **handoff}
        if name == "finish_campaign":
            return accept_finish(args)
        return {"ok": False, "error": f"unknown tool {name}"}

    def _full_v5_post_handoff_note() -> str:
        attempts_left = max(0, state.attempts_max - state.attempts_used)
        ordinary_left = max(0, max_supervisor_turns - usage["turns"])
        return (
            "Assess this handoff before choosing your next action. Identify the most "
            "consequential unresolved question and what a focused investigation could "
            "establish. Prefer that follow-up when it would improve the task. If existing "
            "records resolve the question, inspect them instead. If no further substantive "
            "research is warranted, call draft_campaign and give an honest account of the "
            f"remaining limitations. You have {attempts_left} research attempts, "
            f"{ordinary_left} ordinary turns and a protected tail of {review_tail_turns} "
            "turns remaining. Research is not available once the tail begins."
        )

    def _full_v5_review_note() -> str:
        payload_json = json.dumps(
            {
                "candidate_id": CANDIDATE_ID,
                "revision": gate.revision,
                "fingerprint": gate.fingerprint,
                "candidate": gate.payload,
                "requirement_inventory": requirement_inventory,
            },
            ensure_ascii=False,
        )
        return f"{SUPERVISOR_QUALITY_REVIEW}\nSAVED CANDIDATE (exact):\n{payload_json}"

    def _full_v5_outcome_note(review: dict[str, Any] | None, phase: str) -> str:
        if phase == PHASE_RESEARCH:
            focus = gate.research_focus or "the consequential uncertainty named in the review"
            return (
                f"The quality review of revision {gate.revision} requested targeted research: "
                f"{focus}. Write one focused conduct_research brief for this uncertainty, "
                "reusing prior records. Then draft a revised candidate with draft_campaign."
            )
        if phase == PHASE_FINALIZE:
            return (
                f"Revision {gate.revision} is approved for finalization. Call "
                "finish_campaign with candidate_id and revision."
            )
        issues = [
            f"{row['dimension']} ({row['assessment']}): {row['finding']}"
            + (f" Action: {row['recommended_action']}" if row["recommended_action"] else "")
            for row in (review or {}).get("assessments", [])
            if row["assessment"] != "adequate"
        ]
        detail = " | ".join(issues) if issues else "no specific issues listed"
        return (
            f"Revision {gate.revision} was not approved ({(review or {}).get('decision')}). "
            f"Issues: {detail}. Call draft_campaign with a corrected full candidate; "
            "it becomes a new revision that must be reviewed before finalization."
        )

    def _full_v5_dispatch(
        name: str,
        args: Any,
        *,
        allowed: set[str],
        transition_done: bool,
        turn: int,
        turn_truncated: bool,
    ) -> tuple[dict[str, Any], bool, str | None]:
        """Return (tool output, phase-changed, host notice) for one full-V5 call."""
        nonlocal finished, last_finish_errors, last_finish_payload, last_finish_notice
        if name not in allowed:
            return (
                {
                    "ok": False,
                    "error": f"{name} is not available in phase '{gate.phase}' this turn",
                    "allowed_tools": sorted(allowed),
                },
                False,
                None,
            )
        if name in STATE_CHANGING_TOOLS and transition_done:
            return (
                {
                    "ok": False,
                    "error": (
                        "only one phase-changing tool may succeed per model response; "
                        "continue in the next turn"
                    ),
                },
                False,
                None,
            )
        if name in READ_ONLY_TOOLS:
            if gate.read_only_calls >= READ_ONLY_CALL_CAP:
                return (
                    {
                        "ok": False,
                        "error": (
                            f"read-only lookup budget ({READ_ONLY_CALL_CAP}) is exhausted; "
                            "work from the saved candidate and reviews"
                        ),
                    },
                    False,
                    None,
                )
            gate.read_only_calls += 1
            if not isinstance(args, dict):
                return (
                    _malformed_supervisor_tool_args(name, mode=state.mode, contract_version="v5"),
                    False,
                    None,
                )
            return run_tool(name, args), False, None
        if name == RESEARCH_TOOL:
            if not isinstance(args, dict):
                return (
                    {"ok": False, "error": "conduct_research requires one complete JSON object"},
                    False,
                    None,
                )
            output = run_tool(name, args)
            if output.get("ok") is True:
                return output, True, _full_v5_post_handoff_note()
            return output, False, None
        if name == DRAFT_TOOL:
            if turn_truncated or not args:
                # Keep the last real draft's validation errors; report the notice separately.
                code = OUTPUT_TRUNCATED if turn_truncated else EMPTY_FINISH_PAYLOAD
                problem = _finish_payload_problem(code, mode=state.mode, contract_version="v5")
                last_finish_notice = [str(e) for e in problem.get("errors") or []]
                return problem, False, None
            if not isinstance(args, dict):
                malformed = _malformed_supervisor_tool_args(
                    "finish_campaign", mode=state.mode, contract_version="v5"
                )
                return (
                    malformed,
                    False,
                    None,
                )
            errs = structural_errors(args, mode=state.mode, contract_version="v5")
            if errs:
                gate.last_errors = list(errs)
                last_finish_errors = list(errs)
                return (
                    {
                        "ok": False,
                        "errors": errs,
                        "last_valid_revision": gate.revision,
                        "correction": (
                            "The draft was not stored. The last valid revision is preserved. "
                            "Resend one complete 18-field draft_campaign object."
                        ),
                    },
                    False,
                    None,
                )
            precheck = validate_finish_payload(
                args,
                mode=state.mode,
                charter=state.charter,
                contract_version="v5",
                requirement_inventory=requirement_inventory,
                policy_overrides=policy_overrides,
            )
            ack = gate.record_draft(args, charter_sha256=charter_sha256, precheck=precheck)
            last_finish_payload = copy.deepcopy(args)
            last_finish_errors = list(precheck)
            persist()
            return ack, True, _full_v5_review_note()
        if name == REVIEW_TOOL:
            permitted = gate.research_permitted(turn=turn, attempts_used=state.attempts_used)
            errs, record = gate.validate_review(args, research_permitted=permitted)
            if errs or record is None:
                return {"ok": False, "errors": errs}, False, None
            phase = gate.apply_review(record)
            last_finish_errors = [
                f"{row['dimension']}: {row['finding']}"
                for row in record["assessments"]
                if row["assessment"] == "critical_issue"
            ] or list(last_finish_errors)
            persist()
            out: dict[str, Any] = {
                "ok": True,
                "review_id": record["review_id"],
                "revision": record["revision"],
                "decision": record["decision"],
                "next_phase": phase,
                "research_permitted": record["research_permitted"],
            }
            if record["additional_research_needed"] and not record["research_permitted"]:
                out["note"] = (
                    "The research request was recorded but is not permitted by the remaining "
                    "budget. Revise or finalize an honest nonready candidate."
                )
            return out, True, _full_v5_outcome_note(record, phase)
        if name == FINISH_TOOL:
            if not isinstance(args, dict):
                return (
                    {"ok": False, "error": "finish_campaign requires candidate_id and revision"},
                    False,
                    None,
                )
            reason = gate.finish_block_reason(args)
            if reason:
                return {"ok": False, "errors": [reason]}, False, None
            payload = copy.deepcopy(gate.payload or {})
            completed_runs = [
                env for env in state.run_envelopes if env.get("status") == "completed"
            ]
            if payload.get("status") == "ready" and not completed_runs:
                # Host check for the rerun-7 gap: ready needs at least one completed
                # investigation. This is not an attempt quota; one run suffices.
                errs = [
                    "status 'ready' requires at least one completed research investigation "
                    "in this campaign; use incomplete_budget or blocked if none completed"
                ]
                gate.record_finalize_failure(errs)
                last_finish_errors = errs
                last_finish_payload = payload
                persist()
                return (
                    {
                        "ok": False,
                        "errors": errs,
                        "next_phase": PHASE_REVISION,
                        "correction": "Revise the candidate status with draft_campaign.",
                    },
                    True,
                    _full_v5_outcome_note(None, PHASE_REVISION),
                )
            result = accept_finish(payload)
            if result.get("ok") is False:
                errs = [str(e) for e in result.get("errors") or []] or [
                    "final host validation failed"
                ]
                gate.record_finalize_failure(errs)
                last_finish_errors = errs
                last_finish_payload = payload
                persist()
                return (
                    {
                        "ok": False,
                        "errors": errs,
                        "next_phase": PHASE_REVISION,
                        "correction": (
                            "Final host validation rejected this revision. Revise it with "
                            "draft_campaign and re-review the new revision."
                        ),
                    },
                    True,
                    _full_v5_outcome_note(None, PHASE_REVISION),
                )
            if finished is not None:
                finished["quality_review_binding"] = gate.binding()
                state.finished = finished
            persist()
            return result, True, None
        return {"ok": False, "error": f"unknown tool {name}"}, False, None

    def _run_full_v5_loop() -> None:
        nonlocal finished
        tail_notified = False
        while finished is None and usage["turns"] < total_turn_limit:
            usage["turns"] += 1
            turn = usage["turns"]
            if gate.in_tail(turn) and not tail_notified:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "The ordinary investigation allowance is used. You have "
                            f"{review_tail_turns} protected turns for drafting, quality review "
                            "and finalization. Research is closed. If no candidate exists, "
                            "call draft_campaign now."
                        ),
                    }
                )
                tail_notified = True
            attempts_remaining = max(0, state.attempts_max - state.attempts_used)
            allowed = gate.allowed_tools(turn=turn, attempts_remaining=attempts_remaining)
            turn_tools = [
                tool
                for tool in supervisor_tools(mode=state.mode, contract_version="v5")
                if tool["function"]["name"] in allowed
            ]
            create_kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": turn_tools,
                "timeout": MODEL_TIMEOUT_SECONDS,
                "max_tokens": SUPERVISOR_MAX_OUTPUT_TOKENS,
            }
            if provider_log_dir is not None:
                create_kwargs.update(
                    {
                        "provider_log_dir": provider_log_dir,
                        "provider_log_prefix": "supervisor",
                        "provider_log_turn": turn,
                        "provider_log_kind": "agent_turn",
                    }
                )
            try:
                response = chat_completions_create(
                    client, **create_kwargs, parallel_tool_calls=False
                )
            except TypeError:
                response = chat_completions_create(client, **create_kwargs)
            if response.usage:
                usage["prompt_tokens"] += response.usage.prompt_tokens or 0
                usage["completion_tokens"] += response.usage.completion_tokens or 0
            message = response.choices[0].message
            turn_truncated = getattr(response.choices[0], "finish_reason", None) == "length"
            messages.append(message.model_dump(exclude_none=True))
            tool_calls = list(message.tool_calls or [])
            if not tool_calls:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Continue with one tool call allowed in this phase: "
                            + ", ".join(sorted(allowed))
                            + "."
                        ),
                    }
                )
                continue
            transition_done = False
            notices: list[str] = []
            for call in tool_calls:
                try:
                    args: Any = json.loads(call.function.arguments)
                except json.JSONDecodeError:
                    args = None
                output, changed, notice = _full_v5_dispatch(
                    call.function.name,
                    args,
                    allowed=allowed,
                    transition_done=transition_done,
                    turn=turn,
                    turn_truncated=turn_truncated,
                )
                transition_done = transition_done or changed
                if notice:
                    notices.append(notice)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(output, ensure_ascii=False),
                    }
                )
            for notice in notices:
                messages.append({"role": "user", "content": notice})
            if finished is not None:
                break

    try:
        if full_v5:
            _run_full_v5_loop()
        while (
            not full_v5
            and finished is None
            and usage["turns"] < total_turn_limit + repair_grants_used
        ):
            usage["turns"] += 1
            in_forced_finalize = usage["turns"] > max_supervisor_turns
            is_final_turn = usage["turns"] >= total_turn_limit + repair_grants_used
            if in_forced_finalize and not forced_finalize_notified:
                forced_msg = (
                    "Supervisor turn budget is exhausted. You may use "
                    "get_research_record to verify an existing source or execution "
                    "quote, then call finish_campaign with the best-supported "
                    "handoff you can defend. Do not run new research or invent facts."
                    if v5_mode and not is_final_turn
                    else "Supervisor turn budget is exhausted. Only finish_campaign "
                    "is available. Call finish_campaign now with the "
                    "best-supported handoff you can defend from completed "
                    "investigations. Do not invent facts."
                )
                messages.append({"role": "user", "content": forced_msg})
                forced_finalize_notified = True
                pending_budget_finish = False
            elif pending_budget_finish and force_finish_on_budget:
                lookup_note = (
                    "search_campaign_evidence, get_research_record, or "
                    "list_research_records to inspect existing campaign records"
                    if v5_mode
                    else "search_campaign_evidence to review existing campaign evidence"
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Research attempt budget is exhausted; conduct_research is "
                            f"no longer available. You may use {lookup_note}, or call "
                            "finish_campaign with the best-supported handoff you can "
                            "defend from completed investigations. Use status ready if "
                            "the last handoff established readiness under the charter; "
                            "otherwise use incomplete_budget or blocked with concrete "
                            "open_gaps. Do not invent facts."
                        ),
                    }
                )
                pending_budget_finish = False
            turn_tools = supervisor_tools(mode=state.mode, contract_version=norm_version)
            forced_allowed = (
                {"finish_campaign", "get_research_record"}
                if v5_mode and not is_final_turn
                else {"finish_campaign"}
            )
            if in_forced_finalize:
                turn_tools = [
                    tool
                    for tool in turn_tools
                    if tool["function"]["name"] in forced_allowed
                ]
            elif force_finish_on_budget and state.attempts_used >= state.attempts_max:
                turn_tools = [
                    tool
                    for tool in turn_tools
                    if tool["function"]["name"] != "conduct_research"
                ]
            create_kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": turn_tools,
                "timeout": MODEL_TIMEOUT_SECONDS,
            }
            if v5_mode:
                create_kwargs["max_tokens"] = SUPERVISOR_MAX_OUTPUT_TOKENS
            if provider_log_dir is not None:
                create_kwargs.update(
                    {
                        "provider_log_dir": provider_log_dir,
                        "provider_log_prefix": "supervisor",
                        "provider_log_turn": usage["turns"],
                        "provider_log_kind": "agent_turn",
                    }
                )
            # Prefer provider-side serial tool calls when supported.
            try:
                response = chat_completions_create(
                    client, **create_kwargs, parallel_tool_calls=False
                )
            except TypeError:
                # Drop parallel_tool_calls only; keep provider log kwargs.
                create_kwargs.pop("parallel_tool_calls", None)
                response = chat_completions_create(client, **create_kwargs)
            if response.usage:
                usage["prompt_tokens"] += response.usage.prompt_tokens or 0
                usage["completion_tokens"] += response.usage.completion_tokens or 0
            message = response.choices[0].message
            # finish_reason=length means the completion hit the output ceiling, so any
            # tool arguments in this turn may be cut off.
            turn_truncated = getattr(response.choices[0], "finish_reason", None) == "length"
            messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                messages.append(
                    {
                        "role": "user",
                        "content": "Continue with a tool call; finish with finish_campaign.",
                    }
                )
                continue
            # Host guard: at most one conduct_research per model turn; finish only
            # after a subsequent turn has seen the handoff.
            research_started = False
            finish_repair_requested = False
            for call in message.tool_calls or []:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments)
                except json.JSONDecodeError:
                    args = None
                if name == "conduct_research" and research_started:
                    output = {
                        "ok": False,
                        "error": (
                            "only one conduct_research per supervisor turn; "
                            "wait for the prior handoff before another investigation"
                        ),
                    }
                elif name == "finish_campaign" and research_started:
                    output = {
                        "ok": False,
                        "error": (
                            "cannot finish_campaign in the same turn as conduct_research; "
                            "review the handoff on a subsequent turn before finalizing"
                        ),
                    }
                elif in_forced_finalize and name not in forced_allowed:
                    allowed_str = ", ".join(sorted(forced_allowed))
                    output = {
                        "ok": False,
                        "error": (
                            "supervisor turn budget is exhausted; "
                            f"available tools: {allowed_str}"
                        ),
                    }
                elif (
                    force_finish_on_budget
                    and state.attempts_used >= state.attempts_max
                    and name == "conduct_research"
                ):
                    avail = (
                        "search_campaign_evidence, get_research_record, "
                        "list_research_records, finish_campaign"
                        if v5_mode
                        else "search_campaign_evidence, finish_campaign"
                    )
                    output = {
                        "ok": False,
                        "error": (
                            "research attempt budget is exhausted; "
                            f"available tools: {avail}"
                        ),
                    }
                elif v5_mode and name == "finish_campaign" and (
                    turn_truncated or (isinstance(args, dict) and not args)
                ):
                    code = OUTPUT_TRUNCATED if turn_truncated else EMPTY_FINISH_PAYLOAD
                    output = _finish_payload_problem(
                        code, mode=state.mode, contract_version=norm_version
                    )
                    if in_forced_finalize:
                        finish_repair_requested = True
                elif isinstance(args, dict):
                    if name == "conduct_research":
                        research_started = True
                    output = run_tool(name, args)
                else:
                    output = _malformed_supervisor_tool_args(
                        name, mode=state.mode, contract_version=norm_version
                    )
                if name == "finish_campaign" and output.get("ok") is False:
                    error_code = output.get("error_code")
                    if error_code in (EMPTY_FINISH_PAYLOAD, OUTPUT_TRUNCATED):
                        # Keep the last real draft and its validation errors intact.
                        last_finish_notice = [str(e) for e in output.get("errors") or []]
                    else:
                        if isinstance(args, dict) and args:
                            last_finish_payload = dict(args)
                        errs = output.get("errors")
                        if isinstance(errs, list) and errs:
                            last_finish_errors = [str(e) for e in errs]
                        elif output.get("error"):
                            last_finish_errors = [str(output["error"])]
                    if v5_mode:
                        if in_forced_finalize:
                            lookup_part = (
                                " and get_research_record"
                                if not is_final_turn
                                else ""
                            )
                            correction = (
                                f"Repair the listed errors using existing records{lookup_part} "
                                "and call finish_campaign again. Do not attempt new research or "
                                "Bash execution. Preserve valid content, evidence, and probes; "
                                "submit incomplete_budget or blocked if essential gaps cannot "
                                "be resolved."
                            )
                        elif force_finish_on_budget and state.attempts_used >= state.attempts_max:
                            correction = (
                                "Repair the listed errors using existing records and permitted "
                                "lookup tools (search_campaign_evidence, get_research_record, "
                                "list_research_records), then call finish_campaign again. Do not "
                                "attempt new research. Preserve valid content, evidence, and "
                                "probes; submit incomplete_budget or blocked if essential gaps "
                                "remain."
                            )
                        else:
                            correction = (
                                "Repair the listed errors and call finish_campaign again. Reuse "
                                "valid findings, probes, and existing records. Run "
                                "conduct_research only if essential information is missing and "
                                "budget remains; preserve frozen requirements and do not invent "
                                "evidence."
                            )
                    else:
                        correction = (
                            "Correct the listed errors and call finish_campaign again. "
                            "Preserve valid content and existing evidence. Do not invent "
                            "citations or mark unsupported requirements as supported."
                        )
                        if in_forced_finalize:
                            correction += " No other tools are available."
                    if error_code == OUTPUT_TRUNCATED:
                        correction = (
                            "Your finish_campaign call was cut off at the output token limit. "
                            + correction
                        )
                    elif error_code == EMPTY_FINISH_PAYLOAD:
                        correction = "Your finish_campaign arguments were empty. " + correction
                    output["correction"] = correction
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(output, ensure_ascii=False),
                    }
                )
            # Bounded repair: an empty or truncated finish during forced finalization
            # earns at most MAX_EMPTY_FINISH_REPAIR_TURNS extra turns in total.
            if finish_repair_requested and repair_grants_used < MAX_EMPTY_FINISH_REPAIR_TURNS:
                repair_grants_used += 1
            if finished is not None:
                break
    finally:
        persist()

    if finished is None:
        if not return_unvalidated_on_exhaustion:
            detail = ""
            shown = last_finish_errors or last_finish_notice
            if shown:
                detail = "; last validation errors: " + " | ".join(shown[:5])
            raise ResearchError(
                f"supervisor ended without finish_campaign after {usage['turns']} turns{detail}"
            )
        failed_checks = (
            list(last_finish_errors)
            if last_finish_errors
            else (
                list(last_finish_notice)
                if last_finish_notice
                else [
                    f"supervisor ended after {usage['turns']} turns without calling finish_campaign"
                ]
            )
        )
        unvalidated: dict[str, Any] = dict(last_finish_payload or {})
        unvalidated.update(
            {
                "campaign_id": campaign_id,
                "mode": state.mode,
                "contract_version": output_contract_version(norm_version),
                "attempts_used": state.attempts_used,
                "validated": False,
                "output_contract_incomplete": True,
                "validation_warning": (
                    "Final finish_campaign submission failed host validation; "
                    "output contract may be incomplete."
                ),
                "failed_checks": failed_checks,
            }
        )
        if validated_charter is not None:
            unvalidated["charter"] = validated_charter
        if charter_sha256 is not None:
            unvalidated["charter_sha256"] = charter_sha256
        state.finished = unvalidated
        persist()
        return {
            "campaign_id": campaign_id,
            "objective": objective,
            "validated": False,
            "output_contract_incomplete": True,
            "failed_checks": failed_checks,
            "result": unvalidated,
            "progress": state.to_dict(),
            "usage": usage,
            "transcript": messages,
            "quality_gate": gate.to_dict() if gate is not None else None,
        }
    return {
        "campaign_id": campaign_id,
        "objective": objective,
        "validated": True,
        "result": finished,
        "progress": state.to_dict(),
        "usage": usage,
        "transcript": messages,
        "quality_gate": gate.to_dict() if gate is not None else None,
    }
