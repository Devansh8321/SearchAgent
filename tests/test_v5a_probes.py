"""V5A tests: bounded capture, execution registry, probes, recovery, offline verify."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from test_agent import ScriptedModel
from test_v5bc_contract import _review_args, _v5_payload

from search_agent.agent import research, verify
from search_agent.campaign import CampaignCatalog
from search_agent.finish import verify_campaign_output
from search_agent.host import (
    make_conduct_research,
    make_get_research_record_fn,
    make_list_research_records_fn,
)
from search_agent.probes import (
    ExecutionError,
    ExecutionStore,
    load_execution_index,
    read_execution_snapshot,
    validate_local_probes,
)
from search_agent.quality_gate import REVIEW_DIMENSIONS
from search_agent.sandbox import (
    BoundedByteCapture,
    Sandbox,
    build_output_preview,
)
from search_agent.supervisor import run_supervisor
from tests.brief_fixtures import load_brief
from tests.supervisor_fakes import CallableSupervisor

SAMPLE_CHARTER = load_brief("vpp-training")


class CapturingFakeSandbox:
    """Fake sandbox supporting run_captured() with scripted command outcomes."""

    def __init__(self, workspace: Path, outcomes: dict[str, dict] | None = None):
        self.workspace = workspace
        self.workspace.mkdir(parents=True, exist_ok=True)
        (self.workspace / "note.txt").write_text("hello from workspace file\n")
        self.outcomes = outcomes or {}
        self.commands: list[str] = []
        self.env_info = {
            "image": "python:3.12-bookworm",
            "image_id": "sha256:fakeimage",
            "container_id": "fake12345678",
            "workdir": "/work",
            "observed_limits": {"cpus": "2", "memory": "4g", "pids_limit": 512},
        }

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def annotate_target(self, target_image: str) -> None:
        # Mirrors Sandbox.annotate_target: no Docker, so the fake image never matches.
        self.env_info["target_image"] = target_image
        self.env_info["matches_target"] = False

    def probe_tools(self, names: list[str], timeout: int = 30) -> dict:
        observed = {name: None for name in names}
        self.env_info["observed_tools"] = dict(observed)
        return observed

    def run(self, command: str) -> dict:
        # Used by read_sandbox_file GIT_NAME housekeeping check.
        return {"exit_code": 1, "output": ""}

    def run_captured(self, command: str, timeout: int = 300) -> dict:
        self.commands.append(command)
        spec = self.outcomes.get(command)
        if spec is None:
            text = "2.12.0+cpu 2.2.6 16\n"
            return {
                "status": "completed",
                "exit_code": 0,
                "timed_out": False,
                "infra_error": None,
                "workdir": "/work",
                "started_at": "2026-11-26T20:00:00+00:00",
                "duration_ms": 12,
                "segments": [text],
                "decoding": "utf-8-replace",
                "capture_truncated": False,
                "total_bytes": len(text.encode()),
                "retained_bytes": len(text.encode()),
                "omitted_bytes": 0,
                "output": text,
                "output_truncated": False,
                "sandbox_env": dict(self.env_info),
            }
        return dict(spec)


def test_bounded_byte_capture_complete_and_truncated_segments():
    cap = BoundedByteCapture(max_bytes=100, head_bytes=30, tail_bytes=70)
    cap.feed(b"A" * 40)
    cap.feed(b"B" * 40)
    res = cap.finish()
    assert res["capture_truncated"] is False
    assert res["segments"] == ["A" * 40 + "B" * 40]
    assert res["omitted_bytes"] == 0

    cap2 = BoundedByteCapture(max_bytes=100, head_bytes=30, tail_bytes=70)
    cap2.feed(b"H" * 30 + b"M" * 500 + b"T" * 70)
    res2 = cap2.finish()
    assert res2["capture_truncated"] is True
    assert len(res2["segments"]) == 2
    assert res2["segments"][0] == "H" * 30
    assert res2["segments"][1] == "T" * 70
    assert res2["total_bytes"] == 600
    assert res2["retained_bytes"] == 100
    assert res2["omitted_bytes"] == 500
    # Preview carries truncation marker; stored segments never do.
    preview, truncated = build_output_preview(
        res2["segments"],
        capture_truncated=True,
        omitted_bytes=res2["omitted_bytes"],
        head_chars=10,
        tail_chars=10,
    )
    assert truncated is True
    assert "bytes omitted from capture" in preview
    assert all("omitted" not in seg for seg in res2["segments"])


def test_exit_137_without_timeout_is_nonzero_exit_not_timeout(tmp_path: Path):
    sandbox = Sandbox(tmp_path / "ws")
    sandbox.container = "cid123456789"

    class FakeProc:
        def __init__(self, rc: int, data: bytes, raise_timeout: bool = False):
            self.returncode = rc
            self.stdout = io.BytesIO(data)
            self._raise_timeout = raise_timeout
            self.killed = False

        def wait(self, timeout=None):
            if self._raise_timeout and not self.killed:
                raise subprocess.TimeoutExpired(cmd="docker", timeout=timeout or 1)
            return self.returncode

        def kill(self):
            self.killed = True

    # Immediate exit 137 (e.g. OOM) with a 300s timeout must NOT be misclassified as timeout.
    with patch("search_agent.sandbox.subprocess.Popen", return_value=FakeProc(137, b"Killed\n")):
        res = sandbox.run_captured("python3 big.py", timeout=300)
    assert res["status"] == "nonzero_exit"
    assert res["timed_out"] is False
    assert res["exit_code"] == 137

    # Host TimeoutExpired must be classified as timeout.
    with patch(
        "search_agent.sandbox.subprocess.Popen",
        return_value=FakeProc(137, b"partial\n", raise_timeout=True),
    ):
        res_to = sandbox.run_captured("sleep 999", timeout=1)
    assert res_to["status"] == "timeout"
    assert res_to["timed_out"] is True

    # Popen OSError must be classified as infra_error.
    with patch("search_agent.sandbox.subprocess.Popen", side_effect=OSError("docker unavailable")):
        res_err = sandbox.run_captured("echo hi", timeout=10)
    assert res_err["status"] == "infra_error"
    assert res_err["infra_error"]


def test_execution_store_storage_cap_and_tamper_detection(tmp_path: Path):
    store = ExecutionStore(tmp_path / "executions", run_id="run-1", max_run_bytes=400)
    rec1 = store.add(
        "echo ok",
        {
            "status": "completed",
            "exit_code": 0,
            "segments": ["ok\n"],
            "total_bytes": 3,
            "retained_bytes": 3,
            "omitted_bytes": 0,
            "capture_truncated": False,
        },
        tool_call_id="call_1",
    )
    assert rec1["execution_id"] == "exec_000001"
    assert rec1["storage_cap_exceeded"] is False

    # Oversized second execution exceeds max_run_bytes -> stored with empty segments, still indexed.
    rec2 = store.add(
        "python3 spam.py",
        {
            "status": "completed",
            "exit_code": 0,
            "segments": ["X" * 1000],
            "total_bytes": 1000,
            "retained_bytes": 1000,
            "omitted_bytes": 0,
            "capture_truncated": False,
        },
        tool_call_id="call_2",
    )
    assert rec2["storage_cap_exceeded"] is True
    assert rec2["segment_count"] == 0

    # Tampering with rec1's snapshot breaks integrity verification.
    snap_path = tmp_path / "executions" / rec1["snapshot_file"]
    snap_path.write_text('{"version":1,"segments":["TAMPERED"]}')
    with pytest.raises(ExecutionError, match="SHA-256"):
        read_execution_snapshot(tmp_path / "executions", rec1["snapshot_sha256"])


def test_validate_local_probes_exact_rules_and_rejections(tmp_path: Path):
    store = ExecutionStore(tmp_path / "executions", run_id="run-1")
    rec_ok = store.add(
        "python3 -c \"print('True')\"",
        {
            "status": "completed",
            "exit_code": 0,
            "segments": ["True\nnumpy                     2.2.6\n"],  # 21 spaces
            "total_bytes": 39,
            "retained_bytes": 39,
            "omitted_bytes": 0,
            "capture_truncated": False,
        },
        tool_call_id="call_ok",
    )
    rec_trunc = store.add(
        "python3 big.py",
        {
            "status": "completed",
            "exit_code": 0,
            "segments": ["HEAD_LINE_1\nHEAD_END", "TAIL_START\nTAIL_LINE_2"],
            "total_bytes": 5000,
            "retained_bytes": 42,
            "omitted_bytes": 4958,
            "capture_truncated": True,
        },
        tool_call_id="call_trunc",
    )
    rec_fail = store.add(
        "false",
        {
            "status": "nonzero_exit",
            "exit_code": 1,
            "segments": ["error\n"],
            "total_bytes": 6,
            "retained_bytes": 6,
            "omitted_bytes": 0,
            "capture_truncated": False,
        },
        tool_call_id="call_fail",
    )
    rec_timeout = store.add(
        "sleep 999",
        {
            "status": "timeout",
            "exit_code": 124,
            "timed_out": True,
            "segments": ["still running\n"],
            "total_bytes": 14,
            "retained_bytes": 14,
            "omitted_bytes": 0,
            "capture_truncated": False,
        },
        tool_call_id="call_to",
    )

    def resolve(rid: str, eid: str):
        if rid != "run-1":
            return None, None, "wrong run"
        rec = store.get(eid)
        return (rec, store.root, None) if rec else (None, None, "missing")

    # Valid short quote ("True" < 16 chars) and exact whitespace line pass.
    verified, errors, valid = validate_local_probes(
        [
            {
                "run_id": "run-1",
                "execution_id": rec_ok["execution_id"],
                "output_quote": "True",
                "claim": "Boolean check returned True.",
                "limitations": ["Single sandbox check only."],
            },
            {
                "run_id": "run-1",
                "execution_id": rec_ok["execution_id"],
                "output_quote": "numpy                     2.2.6",  # exact 21 spaces
                "claim": "NumPy 2.2.6 installed.",
                "limitations": ["Sandbox only."],
            },
            {
                "run_id": "run-1",
                "execution_id": rec_trunc["execution_id"],
                "output_quote": "TAIL_LINE_2",
                "claim": "Tail segment matched.",
                "limitations": ["Truncated capture."],
            },
        ],
        resolve_execution=resolve,
        authorized_run_ids={"run-1"},
        require_run_id=True,
    )
    assert errors == []
    assert valid == [0, 1, 2]
    assert verified[0]["tool_call_id"] == "call_ok"
    assert verified[2]["segment_index"] == 1

    # Rejections: altered whitespace (20 spaces), invented ID, unauthorized run,
    # nonzero exit, timeout, synthetic marker, cross-gap splice, empty limitations.
    bad_probes = [
        {
            "run_id": "run-1",
            "execution_id": rec_ok["execution_id"],
            "output_quote": "numpy                    2.2.6",  # 20 spaces != 21
            "claim": "NumPy version.",
            "limitations": ["Sandbox."],
        },
        {
            "run_id": "run-1",
            "execution_id": "exec_999999",
            "output_quote": "True",
            "claim": "Fake exec.",
            "limitations": ["Sandbox."],
        },
        {
            "run_id": "run-other",
            "execution_id": rec_ok["execution_id"],
            "output_quote": "True",
            "claim": "Unauthorized run.",
            "limitations": ["Sandbox."],
        },
        {
            "run_id": "run-1",
            "execution_id": rec_fail["execution_id"],
            "output_quote": "error",
            "claim": "Nonzero exit.",
            "limitations": ["Sandbox."],
        },
        {
            "run_id": "run-1",
            "execution_id": rec_timeout["execution_id"],
            "output_quote": "still running",
            "claim": "Timed out.",
            "limitations": ["Sandbox."],
        },
        {
            "run_id": "run-1",
            "execution_id": rec_trunc["execution_id"],
            "output_quote": "[... output truncated (4958 bytes omitted from capture) ...]",
            "claim": "Synthetic marker.",
            "limitations": ["Sandbox."],
        },
        {
            "run_id": "run-1",
            "execution_id": rec_trunc["execution_id"],
            "output_quote": "HEAD_ENDTAIL_START",
            "claim": "Cross-gap splice.",
            "limitations": ["Sandbox."],
        },
        {
            "run_id": "run-1",
            "execution_id": rec_ok["execution_id"],
            "output_quote": "True",
            "claim": "Missing limitations.",
            "limitations": [],
        },
    ]
    verified2, errors2, valid2 = validate_local_probes(
        bad_probes,
        resolve_execution=resolve,
        authorized_run_ids={"run-1"},
        require_run_id=True,
    )
    assert verified2 == []
    assert valid2 == []
    codes = {e["code"] for e in errors2}
    assert codes == {
        "output_quote_mismatch",
        "unregistered_execution",
        "unauthorized_run",
        "ineligible_execution",
        "synthetic_truncation_marker",
        "quote_spans_capture_gap",
        "missing_limitations",
    }


def test_researcher_v5a_probe_only_and_no_housekeeping_registration(tmp_path: Path):
    sandbox = CapturingFakeSandbox(tmp_path / "workspace")
    steps = [
        ("bash", {"command": "python3 -c 'import torch'"}),
        ("read_sandbox_file", {"path": "note.txt"}),
        (
            "submit",
            {
                "findings": [],
                "local_probes": [
                    {
                        "execution_id": "exec_000001",
                        "output_quote": "2.12.0+cpu 2.2.6 16",
                        "claim": "Sandbox prints PyTorch 2.12.0+cpu and NumPy 2.2.6.",
                        "limitations": ["Applies to this research sandbox only."],
                    }
                ],
                "investigation_summary": {
                    "examined": ["Local Python ML stack"],
                    "established": "PyTorch and NumPy versions in sandbox.",
                    "limitations": "Target solver image not verified.",
                },
            },
        ),
    ]
    result = research(
        "Check local ML runtime",
        out_dir=tmp_path,
        model="fake",
        client=ScriptedModel(steps),
        purpose="evidence_collection",
        planner_brief=load_brief("vpp-training"),
        sandbox=sandbox,
        auto_embedder=False,
    )
    assert result["contract_version"] == "5.1"
    assert len(result["local_probes"]) == 1
    assert result["local_probes"][0]["execution_id"] == "exec_000001"
    # Only the 1 model-issued bash command was registered (not read_sandbox_file's GIT_NAME).
    recorded = load_execution_index(tmp_path)
    assert list(recorded.keys()) == ["exec_000001"]
    assert verify(tmp_path) == []

    # Corrupting the execution snapshot causes offline verify() to fail.
    snap = tmp_path / "executions" / recorded["exec_000001"]["snapshot_file"]
    snap.write_text('{"version":1,"segments":["CORRUPTED"]}')
    errs = verify(tmp_path)
    assert errs and any("SHA-256" in e for e in errs)


def test_failed_researcher_records_survive_and_supervisor_recovers_to_campaign_output(
    tmp_path: Path,
):
    """Slice 1 exit gate: failed researcher -> host attaches execution -> supervisor looks up
    exact record -> finishes campaign citing probe -> offline verify_campaign_output passes.
    """
    campaigns_dir = tmp_path / "campaigns"
    runs_dir = tmp_path / "runs"
    campaign_id = "v5a-recovery-gate"

    # Researcher runs 2 bash commands (turns 1-2), then fails to submit in finalization (3-4).
    researcher_client = ScriptedModel(
        [
            ("bash", {"command": "python3 -c 'print(123)'"}),
            ("bash", {"command": "python3 -c 'import sys; sys.exit(1)'"}),
            ("read_sandbox_file", {"path": "note.txt"}),
            ("read_sandbox_file", {"path": "note.txt"}),
        ]
    )

    def fake_sandbox_factory(ws: Path, _image: str):
        sb = CapturingFakeSandbox(
            ws,
            outcomes={
                "python3 -c 'print(123)'": {
                    "status": "completed",
                    "exit_code": 0,
                    "timed_out": False,
                    "infra_error": None,
                    "workdir": "/work",
                    "started_at": "2026-11-26T20:01:00+00:00",
                    "duration_ms": 8,
                    "segments": ["deterministic: True [0.1, 0.2]\n"],
                    "decoding": "utf-8-replace",
                    "capture_truncated": False,
                    "total_bytes": 31,
                    "retained_bytes": 31,
                    "omitted_bytes": 0,
                    "output": "deterministic: True [0.1, 0.2]\n",
                    "output_truncated": False,
                    "sandbox_env": {"image": "python:3.12-bookworm"},
                },
                "python3 -c 'import sys; sys.exit(1)'": {
                    "status": "nonzero_exit",
                    "exit_code": 1,
                    "timed_out": False,
                    "infra_error": None,
                    "workdir": "/work",
                    "started_at": "2026-11-26T20:01:01+00:00",
                    "duration_ms": 5,
                    "segments": ["boom\n"],
                    "decoding": "utf-8-replace",
                    "capture_truncated": False,
                    "total_bytes": 5,
                    "retained_bytes": 5,
                    "omitted_bytes": 0,
                    "output": "boom\n",
                    "output_truncated": False,
                    "sandbox_env": {"image": "python:3.12-bookworm"},
                },
            },
        )
        return sb

    # Patch Sandbox in host.py so make_conduct_research uses our CapturingFakeSandbox.
    with patch("search_agent.host.Sandbox", side_effect=fake_sandbox_factory):
        conduct = make_conduct_research(
            campaign_id=campaign_id,
            campaigns_dir=campaigns_dir,
            runs_dir=runs_dir,
            model="fake",
            client=researcher_client,
            use_sandbox=True,
            planner_brief=SAMPLE_CHARTER,
            research_kwargs={"max_turns": 4, "auto_embedder": False},
        )

        # Supervisor: (1) conduct_research (fails to submit), (2) list_research_records,
        # (3) get_research_record on exec_000001, (4) finish_campaign citing that execution!
        captured_run_id: dict[str, str] = {}

        def sup_step(messages):
            tool_msgs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
            if len(tool_msgs) == 0:
                return "conduct_research", {"brief": "Verify CPU determinism."}
            if len(tool_msgs) == 1:
                env = tool_msgs[0]
                assert env["status"] == "failed"
                assert env["executions_total"] == 2
                captured_run_id["rid"] = env["run_id"]
                return "list_research_records", {"record_type": "execution", "limit": 10}
            if len(tool_msgs) == 2:
                listed = tool_msgs[1]
                assert listed["ok"] is True and listed["total"] == 2
                return "get_research_record", {
                    "run_id": captured_run_id["rid"],
                    "record_type": "execution",
                    "record_id": "exec_000001",
                }
            if len(tool_msgs) == 3:
                rec_resp = tool_msgs[2]
                assert rec_resp["ok"] is True
                assert "deterministic: True [0.1, 0.2]" in rec_resp["record"]["output"]
                payload = _v5_payload(
                    SAMPLE_CHARTER, status="incomplete_budget", evidence=[], materials=[]
                )
                payload["evidence"] = []
                payload["materials"] = []
                for row in payload["requirement_coverage"]:
                    row["evidence_indices"] = []
                    if row["status"] == "supported":
                        row["status"] = "partial"
                payload["local_probes"] = [
                    {
                        "run_id": captured_run_id["rid"],
                        "execution_id": "exec_000001",
                        "output_quote": "deterministic: True [0.1, 0.2]",
                        "claim": "Two seeded runs matched rounded loss values.",
                        "limitations": ["Small synthetic sandbox probe only."],
                    }
                ]
                return "draft_campaign", payload
            if len(tool_msgs) == 4:
                assert tool_msgs[3]["ok"] is True
                return "submit_quality_review", _review_args(1, "pass")
            return "finish_campaign", {"candidate_id": "candidate_001", "revision": 1}

        sup_client = CallableSupervisor([sup_step] * 6)
        out = run_supervisor(
            planner_brief=SAMPLE_CHARTER,
            campaign_id=campaign_id,
            model="fake",
            client=sup_client,
            conduct_research=conduct,
            max_research_runs=1,
            max_supervisor_turns=6,
            campaigns_dir=campaigns_dir,
        )

    finished = out["result"]
    assert finished["contract_version"] == "5.1"
    assert len(finished["verified_probes"]) == 1
    assert finished["verified_probes"][0]["execution_id"] == "exec_000001"

    saved_path = tmp_path / "campaign-result.json"
    saved_path.write_text(json.dumps(out, indent=2))
    assert verify_campaign_output(saved_path, campaigns_dir) == []


def test_exact_lookup_refuses_path_traversal_and_cross_campaign(tmp_path: Path):
    campaigns_dir = tmp_path / "campaigns"
    run_dir = tmp_path / "runs" / "run-a"
    store = ExecutionStore(run_dir / "executions", run_id="run-a")
    store.add(
        "echo hi",
        {
            "status": "completed",
            "exit_code": 0,
            "segments": ["hi\n"],
            "total_bytes": 3,
            "retained_bytes": 3,
            "omitted_bytes": 0,
            "capture_truncated": False,
        },
    )
    cat = CampaignCatalog(campaigns_dir)
    cat.create_campaign("camp-a")
    cat.create_campaign("camp-b")
    cat.register_run(run_id="run-a", out_dir=run_dir, outcome="findings_accepted")
    cat.attach_run("camp-a", "run-a")
    cat.close()

    get_b = make_get_research_record_fn(campaign_id="camp-b", campaigns_dir=campaigns_dir)
    res_cross = get_b("run-a", "execution", "exec_000001")
    assert res_cross["ok"] is False
    assert "not attached" in res_cross["error"]

    get_a = make_get_research_record_fn(campaign_id="camp-a", campaigns_dir=campaigns_dir)
    res_trav = get_a("run-a", "execution", "../../etc/passwd")
    assert res_trav["ok"] is False
    assert "invalid execution_id" in res_trav["error"]

    res_art = get_a("run-a", "artifact", "art_000001")
    assert res_art["ok"] is False
    assert "V5D" in res_art["error"]

    list_a = make_list_research_records_fn(campaign_id="camp-a", campaigns_dir=campaigns_dir)
    listed = list_a(record_type="execution")
    assert listed["ok"] is True and listed["total"] == 1


def test_v5_supervisor_fails_closed_without_campaigns_dir():
    with pytest.raises(ValueError, match="campaigns_dir"):
        run_supervisor(
            planner_brief=SAMPLE_CHARTER,
            campaign_id="c1",
            model="fake",
            client=CallableSupervisor([]),
            conduct_research=lambda brief: {},
            campaigns_dir=None,
        )


def test_v5_forced_finalization_allows_get_research_record_before_final_turn(tmp_path: Path):
    campaigns_dir = tmp_path / "campaigns"
    run_dir = tmp_path / "runs" / "run-1"
    store = ExecutionStore(run_dir / "executions", run_id="run-1")
    store.add(
        "echo ok",
        {
            "status": "completed",
            "exit_code": 0,
            "segments": ["ok-output\n"],
            "total_bytes": 10,
            "retained_bytes": 10,
            "omitted_bytes": 0,
            "capture_truncated": False,
        },
    )
    cat = CampaignCatalog(campaigns_dir)
    cat.create_campaign("c-ff")
    cat.register_run(run_id="run-1", out_dir=run_dir, outcome="max_turns_exhausted")
    cat.attach_run("c-ff", "run-1")
    cat.close()

    def conduct(_brief: str):
        return {
            "run_id": "run-1",
            "status": "failed",
            "brief": _brief,
            "error": {"kind": "max_turns", "message": "exhausted"},
            "sources_fetched": [],
            "executions_recorded": [{"execution_id": "exec_000001", "status": "completed"}],
            "usage": {},
        }

    def draft_step(_messages):
        payload = _v5_payload(
            SAMPLE_CHARTER,
            status="incomplete_budget",
            evidence=[],
            materials=[],
            coverage=None,
        )
        payload["local_probes"] = [
            {
                "run_id": "run-1",
                "execution_id": "exec_000001",
                "output_quote": "ok-output",
                "claim": "Observed ok-output.",
                "limitations": ["Sandbox only."],
            }
        ]
        return "draft_campaign", payload

    def review_step(_messages):
        return "submit_quality_review", {
            "candidate_id": "candidate_001",
            "revision": 1,
            "decision": "pass",
            "assessments": [
                {
                    "dimension": d,
                    "assessment": "adequate",
                    "finding": f"{d} reviewed.",
                    "evidence_refs": [],
                    "recommended_action": "",
                }
                for d in REVIEW_DIMENSIONS
            ],
            "additional_research_needed": False,
            "research_gap": "",
            "summary": "Reviewed.",
        }

    def finish_step(_messages):
        return "finish_campaign", {"candidate_id": "candidate_001", "revision": 1}

    # Ordinary turns: 1 research + 1 lookup. Tail (review_tail_turns=3): draft, review, finish.
    # Turn 2 is ordinary and lookup-permitted; the tail never offers conduct_research.
    sup = CallableSupervisor(
        [
            ("conduct_research", {"brief": "Probe"}),
            (
                "get_research_record",
                {"run_id": "run-1", "record_type": "execution", "record_id": "exec_000001"},
            ),
            draft_step,
            review_step,
            finish_step,
        ]
    )
    out = run_supervisor(
        planner_brief=SAMPLE_CHARTER,
        campaign_id="c-ff",
        model="fake",
        client=sup,
        conduct_research=conduct,
        max_research_runs=2,
        max_supervisor_turns=2,
        review_tail_turns=3,
        campaigns_dir=campaigns_dir,
    )
    assert out["result"]["status"] == "incomplete_budget"
    # Turn 2 (ordinary) offers the record lookup; the protected tail never offers research.
    turn2_tools = {t["function"]["name"] for t in sup.seen_tools[1]}
    assert "get_research_record" in turn2_tools
    assert "conduct_research" in turn2_tools
    tail_tools = {t["function"]["name"] for t in sup.seen_tools[2]}
    assert "conduct_research" not in tail_tools
    assert "get_research_record" in tail_tools
