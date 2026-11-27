"""CLI contract: the planner brief is validated before any provider call."""

from __future__ import annotations

import json
import sys

import pytest

from search_agent.__main__ import main


def test_campaign_refuses_condensed_brief_before_any_provider_call(
    tmp_path, monkeypatch, capsys
):
    brief = tmp_path / "condensed.json"
    brief.write_text(
        json.dumps(
            {
                "domain": "ml_training",
                "task_family": "vpp_loss_divergence",
                "search_goal": "Find materials.",
                "required_mechanisms": ["x"],
                "research_questions": ["y"],
                "requested_materials": ["z"],
                "constraints": {},
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "search-agent",
            "campaign",
            "--planner-brief",
            str(brief),
            "--campaign-id",
            "c-cli",
            "--out",
            str(tmp_path / "out"),
            "--model",
            "fake",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "planner brief rejected before any provider call" in err
    assert not (tmp_path / "out").exists()


def test_v4_contract_selector_is_gone(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["search-agent", "run", "x", "--out", "y"])
    with pytest.raises(SystemExit):
        main()
    assert "invalid choice" in capsys.readouterr().err
