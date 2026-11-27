"""Production-path regression for V5.1 same-brief memory (spec section 12.3).

Runs the real ``search-agent campaign`` entry point (``__main__.main`` -> ``_campaign``) twice
against one shared trusted catalog. Only two seams are replaced: the OpenAI client constructor
(scripted, offline) and the research-run factory (returns recorded fixture evidence). Brief
validation, the supervisor, finish validation, the offline verifier, the catalog write and the
kickoff rendering all run unmodified.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from search_agent import __main__ as cli
from search_agent.campaign import CampaignCatalog
from search_agent.history import build_same_brief_history, canonical_source_identity
from search_agent.planner import canonical_brief_sha256
from tests.brief_fixtures import hq_dir, load_brief
from tests.test_v5_quality_review import (  # noqa: F401  (fixture re-export)
    DRAFT_TOOL,
    FINISH_REF_1,
    FINISH_TOOL,
    REVIEW_TOOL,
    ScriptedClient,
    _review,
    vpp_campaign,
)

ROOT = Path(__file__).resolve().parents[1]
BRIEF_PATH = hq_dir("vpp-training") / "input" / "planner-brief.json"
VPP = load_brief("vpp-training")
SOURCE_IDENTITY = canonical_source_identity("https://docs.example.org/vpp")

def _designated_draft(good: dict) -> dict:
    """The fixture draft with its first material designated as the primary case.

    Without a designation a campaign contributes no identity to history (spec: only designated
    primary evidence counts), so the identity channel would never be exercised here.
    """
    draft = copy.deepcopy(good)
    mat = draft["materials"][0]
    mat["research_role"] = "primary"
    mat["evidence_indices"] = [0]
    mat["primary_evidence_indices"] = [0]
    return draft


def _valid_script(good: dict) -> list:
    """One research run, a passing quality review, then a validated finish."""
    return [
        [("conduct_research", {"brief": "Establish VPP train/eval mechanism."})],
        [(DRAFT_TOOL, _designated_draft(good))],
        [(REVIEW_TOOL, _review(1, "pass"))],
        [(FINISH_TOOL, FINISH_REF_1)],
    ]


@pytest.fixture()
def cli_env(monkeypatch, vpp_campaign):  # noqa: F811
    """Patch only the provider constructor and the research factory."""
    env = SimpleNamespace(scripts=[], clients=[], fixture=vpp_campaign)

    def fake_openai(*_args, **_kwargs):
        client = ScriptedClient(env.scripts.pop(0))
        env.clients.append(client)
        return client

    import openai

    monkeypatch.setenv("OPENAI_API_KEY", "test-offline")
    monkeypatch.setattr(openai, "OpenAI", fake_openai)
    monkeypatch.setattr(cli, "make_conduct_research", lambda *_a, **_k: vpp_campaign.conduct)
    return env


def _attach_shared_run(campaigns_dir: Path, campaign_id: str) -> None:
    """The fixture's research run is evidence for any campaign that attaches it."""
    with CampaignCatalog(campaigns_dir) as cat:
        cat.create_campaign(campaign_id)
        cat.attach_run(campaign_id, "run-v5-1")


def _campaign_cli(monkeypatch, env, *, campaign_id, out_dir, campaigns_dir, script) -> int:
    env.scripts.append(script)
    argv = [
        "search-agent", "campaign",
        "--planner-brief", str(BRIEF_PATH),
        "--campaign-id", campaign_id,
        "--out", str(out_dir),
        "--campaigns-dir", str(campaigns_dir),
        "--model", "fake",
        "--max-runs", "3",
        "--max-turns", "6",
        "--review-tail-turns", "4",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return int(exc.value.code)


def _history_text(client: ScriptedClient) -> str:
    """The same-brief history exactly as the supervisor put it in its opening message.

    Only this field is checked. Research envelopes carry the same source URLs for the
    current campaign, so a whole-request search would not isolate the memory channel.
    """
    for message in client.requests[0]["messages"]:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, str):
            continue
        try:
            opening = json.loads(content)
        except ValueError:
            continue
        if isinstance(opening, dict) and "same_brief_history" in opening:
            return str(opening["same_brief_history"])
    raise AssertionError("no opening message with same_brief_history was sent")


def _all_user_text(client: ScriptedClient) -> str:
    """Every user message the supervisor sent across all of its requests."""
    parts: list[str] = []
    for request in client.requests:
        for message in request["messages"]:
            if message.get("role") == "user" and isinstance(message.get("content"), str):
                parts.append(message["content"])
    return "\n".join(parts)


def _recorded_status(campaigns_dir: Path, campaign_id: str) -> str:
    with CampaignCatalog(campaigns_dir) as cat:
        rows = [
            r for r in cat.list_campaign_outcomes(canonical_brief_sha256(VPP))
            if r["campaign_id"] == campaign_id
        ]
    assert len(rows) == 1, rows
    return rows[0]["status"]


def test_second_campaign_reads_the_first_verified_campaign_through_the_cli(
    monkeypatch, tmp_path, cli_env
):
    campaigns_dir = tmp_path / "campaigns"  # the fixture's catalog (already holds camp-v5)
    good = cli_env.fixture.good

    code_1 = _campaign_cli(
        monkeypatch, cli_env, campaign_id="camp-v5", out_dir=tmp_path / "out-1",
        campaigns_dir=campaigns_dir, script=_valid_script(good),
    )
    assert code_1 == 0
    assert _recorded_status(campaigns_dir, "camp-v5") == "ready"

    _attach_shared_run(campaigns_dir, "camp-2")
    code_2 = _campaign_cli(
        monkeypatch, cli_env, campaign_id="camp-2", out_dir=tmp_path / "out-2",
        campaigns_dir=campaigns_dir, script=_valid_script(good),
    )
    assert code_2 == 0
    assert _recorded_status(campaigns_dir, "camp-2") == "ready"

    # The second campaign's kickoff carries the first campaign's selected identity.
    assert SOURCE_IDENTITY in _history_text(cli_env.clients[1])

    # The quality review always carries the contribution check; the history note appears only
    # when earlier same-brief campaigns exist (first campaign: none; second: one).
    assert "Contribution check" in _all_user_text(cli_env.clients[0])
    assert "SAME-BRIEF HISTORY CONTEXT" not in _all_user_text(cli_env.clients[0])
    assert "Contribution check" in _all_user_text(cli_env.clients[1])
    assert "SAME-BRIEF HISTORY CONTEXT" in _all_user_text(cli_env.clients[1])

    # Its saved output records exactly what was exposed and that camp-v5 contributed.
    saved = json.loads((tmp_path / "out-2" / "camp-2.json").read_text(encoding="utf-8"))
    exposed = saved["result"]["same_brief_history"]
    assert exposed["prompt_contributing_campaign_ids"] == ["camp-v5"]
    assert exposed["comparison_ready_count"] == 1

    # A fresh catalog (new process semantics) still sees both ready records.
    with CampaignCatalog(campaigns_dir) as cat:
        history = build_same_brief_history(
            cat, brief_sha256=canonical_brief_sha256(VPP), exclude_campaign_id="someone-else"
        )
    ready = {e["campaign_id"] for e in history["prior_campaigns"] if e["status"] == "ready"}
    assert {"camp-v5", "camp-2"} <= ready


def test_tampered_first_output_contributes_nothing_to_the_next_kickoff(
    monkeypatch, tmp_path, cli_env
):
    campaigns_dir = tmp_path / "campaigns"
    good = cli_env.fixture.good

    assert _campaign_cli(
        monkeypatch, cli_env, campaign_id="camp-v5", out_dir=tmp_path / "out-1",
        campaigns_dir=campaigns_dir, script=_valid_script(good),
    ) == 0

    # Edit the saved output after it was recorded: the catalog's digest no longer matches.
    saved_path = tmp_path / "out-1" / "camp-v5.json"
    saved_path.write_text(saved_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    _attach_shared_run(campaigns_dir, "camp-2")
    assert _campaign_cli(
        monkeypatch, cli_env, campaign_id="camp-2", out_dir=tmp_path / "out-2",
        campaigns_dir=campaigns_dir, script=_valid_script(good),
    ) == 0

    assert SOURCE_IDENTITY not in _history_text(cli_env.clients[1])
    saved = json.loads((tmp_path / "out-2" / "camp-2.json").read_text(encoding="utf-8"))
    exposed = saved["result"]["same_brief_history"]
    assert "camp-v5" not in exposed["prompt_contributing_campaign_ids"]
    assert any(r.get("campaign_id") == "camp-v5" for r in exposed["rejected"]), exposed[
        "rejected"
    ]


def test_nonready_first_campaign_is_visible_but_contributes_no_selections(
    monkeypatch, tmp_path, cli_env
):
    campaigns_dir = tmp_path / "campaigns"
    good = cli_env.fixture.good
    # Research but never finish: the turn budget ends the campaign unvalidated.
    stalled = [[("conduct_research", {"brief": "Establish VPP train/eval mechanism."})]]

    assert _campaign_cli(
        monkeypatch, cli_env, campaign_id="camp-v5", out_dir=tmp_path / "out-1",
        campaigns_dir=campaigns_dir, script=stalled,
    ) != 0
    assert _recorded_status(campaigns_dir, "camp-v5") != "ready"

    _attach_shared_run(campaigns_dir, "camp-2")
    assert _campaign_cli(
        monkeypatch, cli_env, campaign_id="camp-2", out_dir=tmp_path / "out-2",
        campaigns_dir=campaigns_dir, script=_valid_script(good),
    ) == 0

    history = _history_text(cli_env.clients[1])
    # Shown as a bounded lead, counted as nonready, never offered as an accepted selection.
    assert "1 nonready" in history
    assert SOURCE_IDENTITY not in history
    saved = json.loads((tmp_path / "out-2" / "camp-2.json").read_text(encoding="utf-8"))
    exposed = saved["result"]["same_brief_history"]
    assert exposed["comparison_ready_count"] == 0
    assert exposed["prompt_contributing_campaign_ids"] == ["camp-v5"]  # lead exposure only


def test_smoke_wrapper_forwards_one_shared_catalog_by_default(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "smoke_v5_supervisor", ROOT / "scripts" / "smoke_v5_supervisor.py"
    )
    smoke = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(smoke)

    def args(**overrides):
        base = dict(
            planner_brief=BRIEF_PATH, campaign_id="vpp-1", model="m",
            out=tmp_path / "smoke", campaigns_dir=None, max_runs=3, max_turns=24,
            review_tail_turns=8, sandbox=False,
        )
        base.update(overrides)
        return Namespace(**base)

    def value(cmd, flag):
        return cmd[cmd.index(flag) + 1]

    first = smoke.build_command(args(), python="py")
    second = smoke.build_command(args(campaign_id="vpp-2"), python="py")
    shared = str((tmp_path / "smoke" / "campaigns").resolve())
    assert value(first, "--campaigns-dir") == shared
    assert value(second, "--campaigns-dir") == shared  # same catalog for both campaigns
    assert value(first, "--out") == str((tmp_path / "smoke" / "vpp-1").resolve())
    assert "--sandbox" not in first

    override = smoke.build_command(args(campaigns_dir=tmp_path / "elsewhere"), python="py")
    assert value(override, "--campaigns-dir") == str((tmp_path / "elsewhere").resolve())

    sandboxed = smoke.build_command(args(sandbox=True), python="py")
    assert sandboxed[-1] == "--sandbox"
