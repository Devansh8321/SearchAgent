"""V3-C: real conduct_research + catalog search + sequential dispatch."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from openai.types.chat import ChatCompletion

from search_agent import (
    CampaignCatalog,
    make_conduct_research,
    make_search_campaign_evidence_fn,
    research,
    run_supervisor,
)
from tests.test_agent import PAGE, URL, ScriptedModel
from tests.test_evidence_collection import findings_submit


def _completion_multi(calls: list[tuple[str, dict]]):
    tool_calls = []
    for i, (name, args) in enumerate(calls):
        tool_calls.append(
            {
                "id": f"call-{i}-{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "created": 0,
            "model": "fake",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": tool_calls,
                    },
                }
            ],
        }
    )


class ScriptedSupervisor:
    def __init__(self, steps):
        self.steps = list(steps)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.briefs: list[str] = []

    def create(self, *, messages, **_):
        step = self.steps.pop(0)
        if callable(step):
            step = step(messages)
        # step is either (name, args) or list[(name, args)] for multi-tool turn
        if isinstance(step, list):
            for name, args in step:
                if name == "conduct_research":
                    self.briefs.append(str(args.get("brief") or ""))
            return _completion_multi(step)
        name, args = step
        if name == "conduct_research":
            self.briefs.append(str(args.get("brief") or ""))
        return _completion_multi([(name, args)])


FINISH_READY = {
    "seed": {
        "domain": "storage formats",
        "problem": "WAL header size is documented as 32 bytes under stated format rules.",
    },
    "evidence": [],
    "status": "ready",
    "confidence": "medium",
    "open_gaps": [],
    "rationale": "sufficient for construction handoff in this fixture",
}


def test_v3c_handoff_attaches_before_next_decision(tmp_path: Path):
    campaigns_dir = tmp_path / "campaigns"
    runs_dir = tmp_path / "runs"
    campaign_id = "wal-c"

    research_client = ScriptedModel(
        [("web_fetch", {"url": URL}), findings_submit()]
    )
    conduct = make_conduct_research(
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        runs_dir=runs_dir,
        model="fake",
        client=research_client,
        research_kwargs={
            "search": lambda q, s: [{"title": "WAL", "url": URL, "snippet": "fmt"}],
            "fetch": lambda url, blocked: (url, PAGE),
            "auto_embedder": False,
        },
    )

    def after_first(messages):
        # After first handoff, campaign should already have the attached run.
        catalog = CampaignCatalog(campaigns_dir)
        rows = catalog._conn.execute(
            "SELECT run_id FROM campaign_runs WHERE campaign_id = ?",
            (campaign_id,),
        ).fetchall()
        catalog.close()
        assert rows, "run must be attached before the next supervisor decision"
        return "finish_campaign", {
            **FINISH_READY,
            "evidence": [
                {
                    "claim": "header is 32 bytes",
                    "run_id": rows[0]["run_id"],
                    "source_id": "src_000001",
                    "quote": "The WAL header is 32 bytes in size and consists of eight",
                }
            ],
        }

    supervisor = ScriptedSupervisor(
        [
            (
                "conduct_research",
                {"brief": "Establish the WAL header size from documentation."},
            ),
            after_first,
        ]
    )
    out = run_supervisor(
        "Find a constructible WAL header problem",
        campaign_id=campaign_id,
        model="fake",
        client=supervisor,
        conduct_research=conduct,
        max_research_runs=3,
        search_evidence_fn=make_search_campaign_evidence_fn(
            campaign_id=campaign_id,
            campaigns_dir=campaigns_dir,
            mode="lexical",
        ),
    )
    assert out["result"]["status"] == "ready"
    tool_msgs = [
        json.loads(m["content"])
        for m in out["transcript"]
        if m.get("role") == "tool"
    ]
    handoffs = [m for m in tool_msgs if m.get("ok") and m.get("status") == "completed"]
    assert handoffs
    assert handoffs[0]["findings"]
    assert "runs_remaining" in handoffs[0]


def test_v3c_gap_directed_second_brief(tmp_path: Path):
    campaigns_dir = tmp_path / "campaigns"
    runs_dir = tmp_path / "runs"
    campaign_id = "lock-c"

    page = (
        "FIFOLock cancellation\n"
        "A waiter can remain blocked after Cancel is called during wait.\n"
        "Trigger conditions are not fully documented in this report.\n"
    )
    url = "https://example.org/fifolock"

    def findings_for(claim: str, quote: str):
        def step(messages):
            fetched = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
            source_id = next(f["source_id"] for f in fetched if "source_id" in f)
            return "submit", {
                "findings": [{"claim": claim, "source_id": source_id, "quote": quote}],
                "investigation_summary": {
                    "examined": [url],
                    "established": claim,
                    "limitations": "",
                },
            }

        return step

    # Two sequential research clients via shared ScriptedModel step queue is awkward;
    # use one client with enough steps for both runs.
    research_client = ScriptedModel(
        [
            ("web_fetch", {"url": url}),
            findings_for(
                "FIFOLock waiter can remain blocked after cancellation",
                "A waiter can remain blocked after Cancel is called during wait.",
            ),
            ("web_fetch", {"url": url}),
            findings_for(
                "Report leaves trigger conditions unspecified",
                "Trigger conditions are not fully documented in this report.",
            ),
        ]
    )
    conduct = make_conduct_research(
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        runs_dir=runs_dir,
        model="fake",
        client=research_client,
        research_kwargs={
            "search": lambda q, s: [{"title": "lock", "url": url, "snippet": "cancel"}],
            "fetch": lambda u, blocked: (u, page),
            "auto_embedder": False,
        },
    )

    gap_brief = (
        "Earlier work established that a FIFOLock waiter can remain blocked after "
        "cancellation, but the exact trigger conditions remain unknown. Investigate "
        "those trigger conditions. Prefer search_evidence for prior campaign sources "
        "before repeating broad discovery."
    )
    supervisor = ScriptedSupervisor(
        [
            (
                "conduct_research",
                {"brief": "Discover cancellation-related FIFOLock failures."},
            ),
            ("conduct_research", {"brief": gap_brief}),
            (
                "finish_campaign",
                {
                    **FINISH_READY,
                    "seed": {
                        "domain": "Python async runtimes",
                        "problem": (
                            "A FIFOLock waiter can remain blocked after cancellation; "
                            "trigger conditions need construction-stage attention."
                        ),
                    },
                    "open_gaps": ["precise trigger conditions"],
                    "status": "incomplete_budget",
                    "confidence": "low",
                    "rationale": "gap named; evidence partial",
                },
            ),
        ]
    )
    out = run_supervisor(
        "Find a constructible cancellation failure",
        campaign_id=campaign_id,
        model="fake",
        client=supervisor,
        conduct_research=conduct,
        max_research_runs=4,
    )
    assert len(supervisor.briefs) == 2
    assert "trigger" in supervisor.briefs[1].lower()
    assert "fifolock" in supervisor.briefs[1].lower() or "blocked" in supervisor.briefs[1].lower()
    assert "search_evidence" in supervisor.briefs[1]
    # First handoff findings available before second conduct in transcript order
    tool_msgs = [
        json.loads(m["content"])
        for m in out["transcript"]
        if m.get("role") == "tool"
    ]
    completed = [m for m in tool_msgs if m.get("status") == "completed"]
    assert len(completed) >= 2
    assert completed[0]["findings"]


def test_v3c_historical_search_after_attach(tmp_path: Path):
    campaigns_dir = tmp_path / "campaigns"
    runs_dir = tmp_path / "runs"
    campaign_id = "hist-c"

    research_client = ScriptedModel(
        [("web_fetch", {"url": URL}), findings_submit()]
    )
    conduct = make_conduct_research(
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        runs_dir=runs_dir,
        model="fake",
        client=research_client,
        research_kwargs={
            "search": lambda q, s: [{"title": "WAL", "url": URL, "snippet": "fmt"}],
            "fetch": lambda url, blocked: (url, PAGE),
            "auto_embedder": False,
        },
    )
    search_fn = make_search_campaign_evidence_fn(
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        mode="lexical",
    )

    def search_then_finish(messages):
        hits = search_fn("WAL header 32 bytes", 5)
        assert hits, "attached run should be searchable via catalog"
        assert hits[0]["run_id"]
        assert hits[0]["source_id"]
        assert hits[0].get("captured_at") is not None or hits[0].get("passage")
        return "finish_campaign", {
            **FINISH_READY,
            "evidence": [
                {
                    "claim": "header is 32 bytes",
                    "run_id": hits[0]["run_id"],
                    "source_id": hits[0]["source_id"],
                    "quote": "The WAL header is 32 bytes in size and consists of eight",
                }
            ],
        }

    supervisor = ScriptedSupervisor(
        [
            ("conduct_research", {"brief": "Establish WAL header size."}),
            ("search_campaign_evidence", {"query": "WAL header", "top_k": 5}),
            search_then_finish,
        ]
    )
    out = run_supervisor(
        "WAL campaign",
        campaign_id=campaign_id,
        model="fake",
        client=supervisor,
        conduct_research=conduct,
        search_evidence_fn=search_fn,
        max_research_runs=3,
    )
    assert out["result"]["status"] == "ready"
    # Researcher-side search_evidence also sees the attached prior run
    follow = ScriptedModel(
        [
            (
                "search_evidence",
                {"query": "WAL header", "top_k": 5},
            ),
            findings_submit(findings=[]),
        ]
    )
    result = research(
        "Confirm prior WAL evidence via search_evidence.",
        out_dir=tmp_path / "follow-run",
        model="fake",
        client=follow,
        purpose="evidence_collection",
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        search=lambda q, s: [],
        fetch=lambda url, blocked: (url, PAGE),
        auto_embedder=False,
        evidence_retrieval="lexical",
    )
    assert result["purpose"] == "evidence_collection"
    transcript = json.loads((tmp_path / "follow-run" / "transcript.json").read_text())
    tool_outs = [json.loads(m["content"]) for m in transcript if m["role"] == "tool"]
    evidence_hits = next(t for t in tool_outs if "results" in t and t.get("ok"))
    assert evidence_hits["results"], "researcher search_evidence should see run-1 source"


def test_v3c_failed_run_keeps_searchable_leads(tmp_path: Path):
    campaigns_dir = tmp_path / "campaigns"
    runs_dir = tmp_path / "runs"
    campaign_id = "fail-c"

    research_client = ScriptedModel([("web_fetch", {"url": URL})])  # no submit
    conduct = make_conduct_research(
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        runs_dir=runs_dir,
        model="fake",
        client=research_client,
        research_kwargs={
            "search": lambda q, s: [{"title": "WAL", "url": URL, "snippet": "fmt"}],
            "fetch": lambda url, blocked: (url, PAGE),
            "auto_embedder": False,
            "max_turns": 1,
        },
    )
    search_fn = make_search_campaign_evidence_fn(
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        mode="lexical",
    )

    supervisor = ScriptedSupervisor(
        [
            ("conduct_research", {"brief": "Try to establish WAL header size."}),
            (
                "finish_campaign",
                {
                    **FINISH_READY,
                    "status": "incomplete_budget",
                    "confidence": "low",
                    "open_gaps": ["no verified findings"],
                    "rationale": "failed investigation left source leads only",
                },
            ),
        ]
    )
    out = run_supervisor(
        "WAL campaign",
        campaign_id=campaign_id,
        model="fake",
        client=supervisor,
        conduct_research=conduct,
        search_evidence_fn=search_fn,
        max_research_runs=2,
    )
    tool_msgs = [
        json.loads(m["content"])
        for m in out["transcript"]
        if m.get("role") == "tool"
    ]
    failed = next(m for m in tool_msgs if m.get("status") == "failed")
    assert failed["sources_fetched"]
    assert "findings" not in failed or not failed.get("findings")
    hits = search_fn("WAL header", 5)
    assert hits, "failed-run sources should still be attached and searchable"


def test_v3c_rejects_second_conduct_research_in_same_turn(tmp_path: Path):
    calls = {"n": 0}

    def mock_conduct(brief: str) -> dict:
        calls["n"] += 1
        return {
            "run_id": f"run-{calls['n']}",
            "status": "completed",
            "brief": brief,
            "findings": [
                {
                    "claim": "c",
                    "source_id": "src_1",
                    "quote": "The WAL header is 32 bytes in size and consists of eight",
                }
            ],
            "sources_fetched": [],
            "usage": {},
        }

    supervisor = ScriptedSupervisor(
        [
            [
                ("conduct_research", {"brief": "first investigation"}),
                ("conduct_research", {"brief": "second investigation same turn"}),
            ],
            (
                "finish_campaign",
                {
                    **FINISH_READY,
                    "rationale": "only one research executed this turn",
                },
            ),
        ]
    )
    out = run_supervisor(
        "obj",
        campaign_id="seq",
        model="fake",
        client=supervisor,
        conduct_research=mock_conduct,
        max_research_runs=4,
    )
    assert calls["n"] == 1
    tool_msgs = [
        json.loads(m["content"])
        for m in out["transcript"]
        if m.get("role") == "tool"
    ]
    assert any(
        m.get("ok") is False and "only one conduct_research" in str(m.get("error", ""))
        for m in tool_msgs
    )
    assert out["result"]["status"] == "ready"


def test_host_provider_log_prefixes_increment(tmp_path: Path, monkeypatch):
    """Host passes research01, research02, … into successive research() calls."""
    prefixes: list[str] = []

    def fake_research(brief, **kwargs):
        prefixes.append(kwargs.get("provider_log_prefix", ""))
        run_id = kwargs["run_id"]
        out_dir = Path(kwargs["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run.json").write_text(
            json.dumps({"run_id": run_id, "outcome": "seed_accepted"})
        )
        return {
            "task": brief,
            "purpose": "evidence_collection",
            "findings": [],
            "model": "fake",
            "run_id": run_id,
        }

    monkeypatch.setattr("search_agent.host.research", fake_research)
    conduct = make_conduct_research(
        campaign_id="pfx",
        campaigns_dir=tmp_path / "campaigns",
        runs_dir=tmp_path / "runs",
        model="fake",
        client=ScriptedModel([]),
        research_kwargs={"auto_embedder": False},
    )
    conduct("first brief")
    conduct("second brief")
    assert prefixes == ["research01", "research02"]


def test_supervisor_writes_provider_logs_beside_checkpoint(tmp_path: Path):
    checkpoint = tmp_path / "results" / "camp" / "checkpoint.json"
    calls = {"n": 0}

    def mock_conduct(brief: str):
        calls["n"] += 1
        return {
            "run_id": f"run-{calls['n']}",
            "status": "ok",
            "brief": brief,
            "findings": [],
            "sources_fetched": [],
            "usage": {},
        }

    class FinishThenStop:
        def __init__(self):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self.create)
            )
            self._done = False

        def create(self, **kwargs):
            if not self._done:
                self._done = True
                return _completion_multi(
                    [
                        (
                            "finish_campaign",
                            {
                                **FINISH_READY,
                                "rationale": "enough already",
                            },
                        )
                    ]
                )
            return _completion_multi(
                [
                    (
                        "finish_campaign",
                        {**FINISH_READY, "rationale": "retry"},
                    )
                ]
            )

    out = run_supervisor(
        "obj",
        campaign_id="camp",
        model="fake",
        client=FinishThenStop(),
        conduct_research=mock_conduct,
        checkpoint_path=checkpoint,
        max_research_runs=2,
    )
    assert out["result"]["status"] == "ready"
    log_dir = checkpoint.parent / "provider"
    logs = sorted(log_dir.glob("supervisor_*.json"))
    assert logs
    assert logs[0].name == "supervisor_0001.json"
    payload = json.loads(logs[0].read_text())
    assert payload["prefix"] == "supervisor"
    assert payload["turn"] == 1
    assert "tools" in payload["request"]
