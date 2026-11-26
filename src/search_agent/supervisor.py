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

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .agent import ResearchError
from .finish import (
    FINISH_SCHEMA_LEGACY,
    finish_schema_for_mode,
    validate_finish_payload,
    verify_cross_run_citations,
)
from .llm import chat_completions_create
from .planner import validate_planner_brief

ConductResearch = Callable[[str], dict[str, Any]]

# Back-compat alias for imports/tests that still reference FINISH_SCHEMA.
FINISH_SCHEMA = FINISH_SCHEMA_LEGACY


def _malformed_supervisor_tool_args(tool_name: str) -> dict[str, Any]:
    """Host feedback when a supervisor tool call's arguments are not valid JSON."""
    examples = {
        "conduct_research": {
            "brief": "Concrete investigation brief for one research run."
        },
        "search_campaign_evidence": {
            "query": "keywords from prior runs",
            "top_k": 5,
        },
        "finish_campaign": {
            "status": "ready",
            "candidate_direction": "one concrete direction",
            "supporting_refs": [{"run_id": "run-…", "source_id": "src_000001"}],
            "open_gaps": [],
            "rationale": "why this handoff is ready under the charter",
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

MODEL_TIMEOUT_SECONDS = 120


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def supervisor_tools(*, mode: str = "legacy") -> list[dict[str, Any]]:
    """Three tools. Finish parameters follow legacy or provisional V4 schema."""
    schema = finish_schema_for_mode(mode)
    finish_props = {
        key: schema["properties"][key] for key in schema["required"] if key in schema["properties"]
    }
    finish_desc = (
        "Submit the supervisor-authored final research handoff using evidence across "
        "research runs. Include domain/problem, cited evidence, status, confidence and "
        "open_gaps."
    )
    if mode == "planner":
        finish_desc += (
            " Also include requirement_coverage, materials, and construction_direction. "
            "Use ready only when mandatory mechanisms/constraints are supported and at "
            "least one primary material is referenced; otherwise incomplete_budget or "
            "blocked. Never invent missing technical facts."
        )
    else:
        finish_desc += (
            " Use ready when READY; incomplete_budget at the attempt ceiling; blocked when "
            "further progress is obstructed. Never invent missing technical facts."
        )
    return [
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
        _tool(
            "finish_campaign",
            finish_desc,
            finish_props,
            list(schema["required"]),
        ),
    ]


class SupervisorState:
    """Compact cross-run planning record (not citable evidence)."""

    def __init__(
        self,
        *,
        campaign_id: str,
        objective: str,
        attempts_max: int,
        charter: dict[str, Any] | None = None,
    ) -> None:
        self.campaign_id = campaign_id
        self.objective = objective
        self.charter = charter
        self.mode = "planner" if charter is not None else "legacy"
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
        elif envelope.get("status") == "failed":
            self.assessment = "failed_run"
        if self.attempts_used >= self.attempts_max:
            self.assessment = "budget_exhausted"

    def snapshot_for_model(self) -> dict[str, Any]:
        data = self.to_dict()
        data.pop("run_envelopes", None)
        data["recent_runs"] = [
            {
                "run_id": env.get("run_id"),
                "status": env.get("status"),
                "brief": env.get("brief"),
                "findings": env.get("findings") or [],
                "investigation_summary": env.get("investigation_summary"),
                "error": env.get("error"),
            }
            for env in self.run_envelopes[-5:]
        ]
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
) -> dict[str, Any]:
    """Run the supervisor loop. ``conduct_research`` is injected (mocked in V3-A).

    Pass either a legacy string ``objective`` or a validated V4 ``charter``
    (condensed Issue #1 planner brief). Do not pass both conflicting contracts;
    when ``charter`` is set it is authoritative and ``objective`` defaults to
    ``search_goal``.

    ``campaigns_dir`` enables host cross-run citation checks on finish (V4).

    Provider turn logs go under ``provider_log_dir`` as ``supervisor_TTTT.json``.
    When omitted and ``checkpoint_path`` is set, defaults to
    ``checkpoint_path.parent / "provider"``.
    """
    validated_charter: dict[str, Any] | None = None
    if charter is not None:
        validated_charter = validate_planner_brief(charter)
        if objective is None:
            objective = str(validated_charter["search_goal"])
    elif objective is None:
        raise ValueError("run_supervisor requires objective or charter")
    objective = str(objective)

    state = SupervisorState(
        campaign_id=campaign_id,
        objective=objective,
        attempts_max=max_research_runs,
        charter=validated_charter,
    )
    if checkpoint_path and Path(checkpoint_path).is_file():
        prior = json.loads(Path(checkpoint_path).read_text())
        prior_id = str(prior.get("campaign_id") or "")
        if prior_id and prior_id != campaign_id:
            raise ValueError(
                f"checkpoint campaign_id {prior_id!r} does not match {campaign_id!r}"
            )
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

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SUPERVISOR_SYSTEM},
        {
            "role": "user",
            "content": json.dumps(opening, ensure_ascii=False),
        },
    ]
    usage = {"turns": 0, "prompt_tokens": 0, "completion_tokens": 0}
    finished: dict[str, Any] | None = None
    pending_budget_finish = False

    def persist() -> None:
        if checkpoint_path is None:
            return
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2))

    def search_campaign_evidence(query: str, top_k: int = 5) -> dict[str, Any]:
        if search_evidence_fn is not None:
            return {"results": search_evidence_fn(query, top_k)}
        return {
            "results": [],
            "note": "no campaign evidence backend in V3-A (inject search_evidence_fn)",
        }

    def accept_finish(args: dict[str, Any]) -> dict[str, Any]:
        errors = validate_finish_payload(args, mode=state.mode, charter=state.charter)
        if errors:
            return {"ok": False, "errors": errors}
        if campaigns_dir is not None and (args.get("evidence") or args.get("materials")):
            authorized = {
                str(env.get("run_id") or "")
                for env in state.run_envelopes
                if env.get("run_id")
            }
            cite_errors = verify_cross_run_citations(
                args,
                campaign_id=campaign_id,
                campaigns_dir=Path(campaigns_dir),
                authorized_run_ids=authorized,
            )
            if cite_errors:
                return {"ok": False, "errors": cite_errors}
        nonlocal finished
        finished = {
            **args,
            "campaign_id": campaign_id,
            "objective": objective,
            "attempts_used": state.attempts_used,
            "mode": state.mode,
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
            if state.attempts_used >= state.attempts_max:
                pending_budget_finish = True
            persist()
            return {"ok": True, **handoff}
        if name == "finish_campaign":
            return accept_finish(args)
        return {"ok": False, "error": f"unknown tool {name}"}

    try:
        while finished is None and usage["turns"] < max_supervisor_turns:
            usage["turns"] += 1
            if pending_budget_finish and force_finish_on_budget:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Research attempt budget is exhausted. Call finish_campaign now "
                            "with the best-supported handoff you can defend from completed "
                            "investigations. Use status ready if the last handoff established "
                            "readiness under the charter (mandatory mechanisms/constraints "
                            "supported); otherwise use incomplete_budget or blocked with "
                            "concrete open_gaps. Do not invent facts."
                        ),
                    }
                )
                pending_budget_finish = False
            # Finish-only phase: once the research budget is spent, the host exposes
            # only finish_campaign. Remaining evidence is reused from handoffs already
            # in hand; no further discovery or historical search is offered.
            turn_tools = supervisor_tools(mode=state.mode)
            if force_finish_on_budget and state.attempts_used >= state.attempts_max:
                turn_tools = [
                    tool for tool in turn_tools
                    if tool["function"]["name"] == "finish_campaign"
                ]
            create_kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": turn_tools,
                "timeout": MODEL_TIMEOUT_SECONDS,
            }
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
                elif (
                    force_finish_on_budget
                    and state.attempts_used >= state.attempts_max
                    and name != "finish_campaign"
                ):
                    output = {
                        "ok": False,
                        "error": (
                            "research budget is exhausted; the only available tool is "
                            "finish_campaign"
                        ),
                    }
                elif isinstance(args, dict):
                    if name == "conduct_research":
                        research_started = True
                    output = run_tool(name, args)
                else:
                    output = _malformed_supervisor_tool_args(name)
                if (
                    force_finish_on_budget
                    and state.attempts_used >= state.attempts_max
                    and name == "finish_campaign"
                    and output.get("ok") is False
                ):
                    output["correction"] = (
                        "finish_campaign was rejected. Correct the listed errors and call "
                        "finish_campaign again. No other tools are available."
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(output, ensure_ascii=False),
                    }
                )
            if finished is not None:
                break
    finally:
        persist()

    if finished is None:
        raise ResearchError(
            f"supervisor ended without finish_campaign after {usage['turns']} turns"
        )
    return {
        "campaign_id": campaign_id,
        "objective": objective,
        "result": finished,
        "progress": state.to_dict(),
        "usage": usage,
        "transcript": messages,
    }
