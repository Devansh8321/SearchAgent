"""Deterministic tests for same-brief campaign summaries and history (V5.1 follow-up Section 2-3).

Covers record extraction from the real nested campaign output shape, ready versus nonready
provenance, researcher directions and their reconciliation with the accepted seed, bounded
history, exact-brief isolation, tamper rejection, and the supervisor's brief-hash guard.

No provider, Docker daemon or network access is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from search_agent.agent import load_findings_schema, research
from search_agent.campaign import CampaignCatalog
from search_agent.directions import MAX_DIRECTIONS, normalize_directions
from search_agent.history import (
    HISTORY_SCHEMA,
    MAX_HISTORY_TEXT_CHARS,
    build_campaign_summary,
    build_same_brief_history,
    canonical_source_identity,
    file_sha256,
    format_same_brief_history,
    primary_material_summary,
)
from search_agent.history import record_campaign_summary as _record_campaign_summary
from search_agent.host import format_campaign_context
from search_agent.outcome import build_run_outcome
from search_agent.planner import canonical_brief_sha256
from search_agent.supervisor import run_supervisor
from tests.brief_fixtures import load_brief
from tests.test_agent import ScriptedModel
from tests.test_v5_quality_review import (  # noqa: F401  (fixture re-export)
    DRAFT_TOOL,
    FINISH_REF_1,
    FINISH_TOOL,
    REVIEW_TOOL,
    _review,
    _run,
    _user_texts,
    vpp_campaign,
)

VPP = load_brief("vpp-training")
RISK = load_brief("risk-scorer")

CASE_URL = "https://github.com/org/repo/issues/42"
MIRROR_URL = "https://www.GitHub.com/org/repo/issues/42/?utm_source=mirror"
OTHER_URL = "https://example.org/background/guide"


# ---------------------------------------------------------------- fixtures


def _catalog(tmp_path: Path) -> CampaignCatalog:
    (tmp_path / "campaigns").mkdir(exist_ok=True)
    return CampaignCatalog(tmp_path / "campaigns")


def _campaign(cat: CampaignCatalog, campaign_id: str, sources: dict[str, str]) -> None:
    """Create a campaign with one run whose sources map source_id -> origin URL."""
    cat.create_campaign(campaign_id)
    run_id = f"run-{campaign_id}"
    run_dir = cat.root / run_id
    run_dir.mkdir(exist_ok=True)
    cat._conn.execute(
        "INSERT INTO runs(run_id, out_dir, purpose, outcome, started_at, ended_at, source_count)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (run_id, str(run_dir), "evidence_collection", "findings_accepted", "t", "t", len(sources)),
    )
    cat._conn.execute(
        "INSERT INTO campaign_runs(campaign_id, run_id, attached_at) VALUES (?, ?, ?)",
        (campaign_id, run_id, "t"),
    )
    for source_id, url in sources.items():
        cat._conn.execute(
            "INSERT INTO source_occurrences(run_id, source_id, kind, origin_url, requested_url,"
            " final_url, content_sha256, captured_at, text_path)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, source_id, "web_fetch", url, url, url, "0" * 64, "t",
             str(run_dir / f"{source_id}.txt")),
        )
    cat._conn.commit()


def _material(mid: str, role: str | None, evidence_indices=None, **extra) -> dict:
    row = {
        "material_id": mid,
        "description": f"material {mid}",
        "origin": "author_generated",
        "visibility": "solver_visible",
        "intended_use": "public fixture",
    }
    if role is not None:
        row["research_role"] = role
    if evidence_indices is not None:
        row["evidence_indices"] = evidence_indices
        if role == "primary":
            # Fixture default: a primary material designates its own evidence as the case.
            row["primary_evidence_indices"] = list(evidence_indices)
    row.update(extra)
    return row


def _seed(materials, evidence, *, status="ready", rationale="fixture rationale", artifacts=()):
    return {
        "status": status,
        "rationale": rationale,
        "materials": materials,
        "evidence": evidence,
        "artifacts": list(artifacts),
    }


def _output(campaign_id: str, brief_sha: str, seed: dict, *, validated=True, envelopes=()):
    """Mirror the real saved shape: seed under ``result``, runs under ``progress``."""
    return {
        "campaign_id": campaign_id,
        "validated": validated,
        "result": {**seed, "campaign_id": campaign_id, "planner_brief_sha256": brief_sha},
        "progress": {"run_envelopes": list(envelopes)},
    }


def _envelope(run_id: str, *, status="completed", established="", directions=None) -> dict:
    summary = {"examined": ["inspected"], "established": established, "limitations": "none"}
    if directions is not None:
        summary["directions"] = directions
    return {"run_id": run_id, "status": status, "brief": "b", "findings": [],
            "investigation_summary": summary}


def record_campaign_summary(result, *, catalog, output_path, verified, supplied_history=None):
    """Save the campaign output exactly as the production CLI does (the saved file is the
    result), then record its summary. Saved outputs therefore always carry their identity,
    which the read-side integrity checks require. Tests that tamper with the file do so after
    recording."""
    Path(output_path).write_text(json.dumps(result), encoding="utf-8")
    return _record_campaign_summary(
        result, catalog=catalog, output_path=output_path, verified=verified,
        supplied_history=supplied_history,
    )


def _save(tmp_path: Path, name: str, body: dict) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _ready_case_output(cid: str, brief_sha: str, envelopes=()) -> dict:
    """A ready seed whose one primary material cites a source registered at CASE_URL."""
    evidence = [{"run_id": f"run-{cid}", "source_id": "src_000001", "quote": "q", "claim": "c"}]
    materials = [_material("case", "primary", evidence_indices=[0],
                           intended_use="reproduces the failure")]
    artifacts = [{"artifact_id": "art-1", "material_id": "case", "description": "fixture file"}]
    return _output(cid, brief_sha,
                   _seed(materials, evidence, artifacts=artifacts), envelopes=envelopes)


# ---------------------------------------------------------------- identity


def test_canonical_source_identity_normalizes_equivalent_urls():
    a = canonical_source_identity("HTTPS://www.Example.com:443/a/b/?utm_source=x&b=2&a=1#frag")
    b = canonical_source_identity("https://example.com/a/b?a=1&b=2")
    assert a == b
    assert canonical_source_identity("https://example.com/a") != canonical_source_identity(
        "https://example.com/b"
    )
    assert canonical_source_identity("not a url") == ""
    assert canonical_source_identity("") == ""


def test_primary_material_summary_resolves_identity_and_contributions(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "camp-1", {"src_000001": CASE_URL})
        seed = _ready_case_output("camp-1", brief_sha)["result"]
        attached = primary_material_summary(seed, cat, "camp-1")
        assert attached[0]["identities"] == [canonical_source_identity(CASE_URL)]
        assert attached[0]["intended_use"] == "reproduces the failure"
        assert attached[0]["artifacts"] == [{"artifact_id": "art-1", "description": "fixture file"}]
        # The same evidence row resolves to nothing under a different campaign.
        assert primary_material_summary(seed, cat, "camp-2")[0]["identities"] == []


# ---------------------------------------------------------------- status and extraction


def test_ready_verified_campaign_records_selected_materials(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "camp-1", {"src_000001": CASE_URL})
        out = _save(tmp_path, "camp-1", {"x": 1})
        summary = record_campaign_summary(
            _ready_case_output("camp-1", brief_sha), catalog=cat, output_path=out, verified=True
        )
        assert summary["outcome_status"] == "ready"
        assert [m["material_id"] for m in summary["selected_primary_materials"]] == ["case"]
        assert summary["decision_rationale"] == "fixture rationale"
        row = cat.list_campaign_outcomes(brief_sha)[0]
        assert row["status"] == "ready" and len(row["materials"]) == 1


def test_ready_seed_that_fails_offline_verification_is_recorded_as_incomplete(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "camp-1", {"src_000001": CASE_URL})
        out = _save(tmp_path, "camp-1", {"x": 1})
        summary = record_campaign_summary(
            _ready_case_output("camp-1", brief_sha, envelopes=[_envelope("run-camp-1")]),
            catalog=cat, output_path=out, verified=False,
        )
        assert summary["outcome_status"] == "incomplete"
        assert "selected_primary_materials" not in summary
        assert summary["draft_candidates"][0]["material_id"] == "case"
        row = cat.list_campaign_outcomes(brief_sha)[0]
        assert row["status"] == "incomplete" and row["materials"] == []


@pytest.mark.parametrize(
    "result_kwargs, envelopes, expected",
    [
        ({"validated": True, "status": "incomplete_budget"}, [_envelope("run-x")], "incomplete"),
        ({"validated": True, "status": "incomplete_budget"}, [], "failed"),
        ({"validated": False, "status": "ready"}, [_envelope("run-x")], "incomplete"),
        ({"validated": False, "status": "ready"}, [], "failed"),
    ],
)
def test_nonready_campaigns_are_persisted_as_nonready_and_never_establish_selections(
    tmp_path, result_kwargs, envelopes, expected
):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "camp-1", {"src_000001": CASE_URL})
        seed = _seed(
            [_material("case", "primary", evidence_indices=[0])],
            [{"run_id": "run-camp-1", "source_id": "src_000001", "quote": "q", "claim": "c"}],
            status=result_kwargs["status"],
        )
        output = _output("camp-1", brief_sha, seed, validated=result_kwargs["validated"],
                         envelopes=envelopes)
        out = _save(tmp_path, "camp-1", {"x": 1})
        summary = record_campaign_summary(output, catalog=cat, output_path=out, verified=False)
        assert summary["outcome_status"] == expected
        row = cat.list_campaign_outcomes(brief_sha)[0]
        assert row["status"] == expected
        assert row["materials"] == []
        assert "selected_primary_materials" not in row["summary"]


def test_record_returns_none_without_campaign_or_brief_identity(tmp_path):
    with _catalog(tmp_path) as cat:
        out = _save(tmp_path, "anon", {})
        assert record_campaign_summary(
            {"validated": True, "result": {"status": "ready"}}, catalog=cat,
            output_path=out, verified=True,
        ) is None


# ---------------------------------------------------------------- directions


def test_directions_keep_researcher_disposition_and_reconcile_with_the_seed(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "camp-1", {"src_000001": CASE_URL, "src_000002": OTHER_URL})
        directions = [
            {"direction": "reproduce the upstream case", "disposition": "selected",
             "source_ids": ["src_000001"]},
            {"direction": "general guide", "disposition": "investigated",
             "source_ids": ["src_000002"]},
            {"direction": "unrelated mirror", "disposition": "rejected",
             "reason": "wrong version", "source_ids": ["src_000002"]},
            {"direction": "no sources cited", "disposition": "unresolved"},
        ]
        output = _output(
            "camp-1", brief_sha,
            _seed(
                [_material("case", "primary", evidence_indices=[0])],
                [{"run_id": "run-camp-1", "source_id": "src_000001", "quote": "q", "claim": "c"}],
            ),
            envelopes=[_envelope("run-camp-1", directions=directions)],
        )
        summary = build_campaign_summary(output, catalog=cat, verified=True)
        by_name = {entry["direction"]: entry for entry in summary["directions"]}
        assert by_name["reproduce the upstream case"]["final_seed_relation"] == "primary"
        assert by_name["reproduce the upstream case"]["researcher_disposition"] == "selected"
        assert by_name["general guide"]["final_seed_relation"] == "not_in_final_seed"
        assert by_name["general guide"]["researcher_disposition"] == "investigated"
        assert by_name["no sources cited"]["final_seed_relation"] == "unknown"
        assert "reason" not in by_name["no sources cited"]
        rejected = [
            e for e in summary["directions"]
            if e["researcher_disposition"] == "rejected" and "reason" in e
        ]
        assert [e["direction"] for e in rejected] == ["unrelated mirror"]
        assert rejected[0]["reason"] == "wrong version"


def test_a_direction_without_a_reason_is_never_presented_as_a_rejection(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "camp-1", {"src_000001": OTHER_URL})
        output = _output(
            "camp-1", brief_sha, _seed([], []),
            envelopes=[_envelope("run-camp-1", directions=[
                {"direction": "dropped lead", "disposition": "rejected", "source_ids": []},
            ])],
        )
        summary = build_campaign_summary(output, catalog=cat, verified=True)
        assert summary["directions"][0]["researcher_disposition"] == "rejected"
        assert "reason" not in summary["directions"][0]
        assert [d for d in summary["directions"] if "reason" in d] == []


def test_unregistered_source_refs_do_not_gain_identity_and_are_counted(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "camp-1", {"src_000001": CASE_URL})
        output = _output(
            "camp-1", brief_sha,
            _seed([_material("case", "primary", evidence_indices=[0])],
                  [{"run_id": "run-camp-1", "source_id": "src_000001", "quote": "q",
                    "claim": "c"}]),
            envelopes=[_envelope("run-camp-1", directions=[
                {"direction": "guessed id", "disposition": "investigated",
                 "source_ids": ["src_999999"]},
            ])],
        )
        summary = build_campaign_summary(output, catalog=cat, verified=True)
        entry = summary["directions"][0]
        assert entry["source_identities"] == []
        assert entry["unresolved_source_refs"] == 1
        assert entry["final_seed_relation"] == "unknown"


def test_directions_are_marked_no_accepted_seed_for_nonready_campaigns(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "camp-1", {"src_000001": CASE_URL})
        output = _output(
            "camp-1", brief_sha, _seed([], [], status="incomplete_budget"),
            envelopes=[_envelope("run-camp-1", directions=[
                {"direction": "lead", "disposition": "investigated",
                 "source_ids": ["src_000001"]},
            ])],
        )
        summary = build_campaign_summary(output, catalog=cat, verified=False)
        assert summary["directions"][0]["final_seed_relation"] == "no_accepted_seed"


def test_directions_and_observations_are_bounded(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    many = [
        {"direction": f"direction {i}", "disposition": "investigated"}
        for i in range(MAX_DIRECTIONS)
    ]
    envelopes = [
        _envelope(f"run-{i}", directions=many, established=f"observation {i}")
        for i in range(6)
    ]
    with _catalog(tmp_path) as cat:
        _campaign(cat, "camp-1", {})
        summary = build_campaign_summary(
            _output("camp-1", brief_sha, _seed([], []), envelopes=envelopes),
            catalog=cat, verified=False,
        )
    # Storage keeps every investigation and direction; the prompt is bounded separately in
    # format_same_brief_history. No silent truncation below the defensive storage cap.
    assert len(summary["directions"]) == 6 * MAX_DIRECTIONS
    assert len(summary["investigations"]) == 6
    assert "omissions" not in summary
    assert len(summary["directions"]) > MAX_DIRECTIONS


def test_normalize_directions_drops_invalid_entries_and_omits_empty_reasons():
    raw = [
        {"direction": "  kept  ", "disposition": "rejected", "reason": "  "},
        {"direction": "bad disposition", "disposition": "maybe"},
        {"direction": "", "disposition": "investigated"},
        "not a dict",
        {"direction": "with refs", "disposition": "selected", "reason": "fits",
         "source_ids": ["a", "a", ""], "execution_ids": ["exec_000001"]},
    ]
    normalized = normalize_directions(raw)
    assert normalized == [
        {"direction": "kept", "disposition": "rejected"},
        {"direction": "with refs", "disposition": "selected", "reason": "fits",
         "source_ids": ["a"], "execution_ids": ["exec_000001"]},
    ]


# ---------------------------------------------------------------- history retrieval


def test_history_is_scoped_to_exact_brief_and_excludes_the_current_campaign(tmp_path):
    vpp_sha = canonical_brief_sha256(VPP)
    risk_sha = canonical_brief_sha256(RISK)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        out = _save(tmp_path, "c1", {"seed": "one"})
        record_campaign_summary(_ready_case_output("c1", vpp_sha), catalog=cat,
                                output_path=out, verified=True)
        assert build_same_brief_history(
            cat, brief_sha256=risk_sha, exclude_campaign_id="c2"
        )["prior_campaigns"] == []
        assert build_same_brief_history(
            cat, brief_sha256=vpp_sha, exclude_campaign_id="c1"
        )["prior_campaigns"] == []
        seen = build_same_brief_history(cat, brief_sha256=vpp_sha, exclude_campaign_id="c2")
        assert [p["campaign_id"] for p in seen["prior_campaigns"]] == ["c1"]


def test_history_includes_nonready_directions_without_materials(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        out = _save(tmp_path, "c1", {"seed": "one"})
        output = _output(
            "c1", brief_sha, _seed([], [], status="incomplete_budget"),
            envelopes=[_envelope("run-c1", established="partial", directions=[
                {"direction": "unfinished lead", "disposition": "unresolved"},
            ])],
        )
        record_campaign_summary(output, catalog=cat, output_path=out, verified=False)
        history = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c2")
    entry = history["prior_campaigns"][0]
    assert entry["status"] == "incomplete"
    assert entry["materials"] == []
    assert entry["directions"][0]["direction"] == "unfinished lead"


def test_history_rejects_missing_or_tampered_saved_output(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        out = _save(tmp_path, "c1", {"seed": "one"})
        record_campaign_summary(_ready_case_output("c1", brief_sha), catalog=cat,
                                output_path=out, verified=True)
        out.write_text(json.dumps({"seed": "tampered"}), encoding="utf-8")
        tampered = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c2")
        assert tampered["prior_campaigns"] == []
        assert tampered["rejected"][0]["campaign_id"] == "c1"

        out.unlink()
        missing = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c2")
        assert missing["prior_campaigns"] == [] and len(missing["rejected"]) == 1


def test_history_rejects_an_edited_summary_row_even_if_the_saved_output_is_intact(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        out = _save(tmp_path, "c1", {"seed": "one"})
        record_campaign_summary(_ready_case_output("c1", brief_sha), catalog=cat,
                                output_path=out, verified=True)
        cat._conn.execute(
            "UPDATE campaign_outcomes SET summary_json = ? WHERE campaign_id = 'c1'",
            ('{"materials": [{"material_id": "forged", "identities": []}]}',),
        )
        cat._conn.commit()
        history = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c2")
    assert history["prior_campaigns"] == []
    assert "digest" in history["rejected"][0]["reason"]


def test_history_text_is_labelled_and_lists_only_ready_selections_with_deduplicated_identities(
    tmp_path,
):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        for cid in ("c1", "c2"):
            _campaign(cat, cid, {"src_000001": CASE_URL})
            out = _save(tmp_path, cid, {"id": cid})
            record_campaign_summary(_ready_case_output(cid, brief_sha), catalog=cat,
                                    output_path=out, verified=True)
        history = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c3")
    text = format_same_brief_history(history)
    identity = canonical_source_identity(CASE_URL)
    # Deduplicated in the aggregate section: one line, counted across both campaigns.
    aggregate_lines = [line for line in text.splitlines() if line.startswith(f"- {identity}")]
    assert aggregate_lines == [f"- {identity} (selected in 2 campaign(s))"]
    assert "not evidence" in text
    assert "campaign c1" in text and "campaign c2" in text


def test_mirror_urls_resolve_to_the_same_identity_for_history(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        _campaign(cat, "c2", {"src_000001": MIRROR_URL})
        for cid in ("c1", "c2"):
            out = _save(tmp_path, cid, {"id": cid})
            record_campaign_summary(_ready_case_output(cid, brief_sha), catalog=cat,
                                    output_path=out, verified=True)
        history = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c3")
    identities = {
        identity
        for entry in history["prior_campaigns"]
        for material in entry["materials"]
        for identity in material["identities"]
    }
    assert identities == {canonical_source_identity(CASE_URL)}


def test_history_text_is_bounded_even_for_large_histories():
    huge = {
        "prior_campaigns": [
            {
                "campaign_id": f"c{i}",
                "status": "ready",
                "materials": [
                    {"material_id": f"m{i}-{j}", "description": "x" * 200,
                     "identities": [f"https://example.com/{i}/{j}/{k}" for k in range(4)]}
                    for j in range(8)
                ],
            }
            for i in range(8)
        ]
    }
    text = format_same_brief_history(huge)
    assert len(text) <= MAX_HISTORY_TEXT_CHARS


def test_supervisor_rejects_history_built_for_another_brief(tmp_path):
    with pytest.raises(ValueError, match="different planner brief hash"):
        run_supervisor(
            planner_brief=VPP,
            campaign_id="camp-x",
            model="fake",
            client=None,
            conduct_research=lambda brief: {},
            campaigns_dir=tmp_path / "campaigns",
            same_brief_history={"brief_sha256": "0" * 64, "prior_campaigns": []},
        )


def test_history_text_labels_nonready_leads_and_shows_reasons_only_when_recorded(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        out = _save(tmp_path, "c1", {"seed": "one"})
        output = _output(
            "c1", brief_sha, _seed([], [], status="incomplete_budget"),
            envelopes=[_envelope("run-c1", directions=[
                {"direction": "unfinished lead", "disposition": "unresolved",
                 "execution_ids": ["exec_000007"]},
                {"direction": "dead end", "disposition": "rejected",
                 "reason": "license forbids reuse"},
            ])],
        )
        record_campaign_summary(output, catalog=cat, output_path=out, verified=False)
        history = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c2")
    text = format_same_brief_history(history)
    assert "No verified prior selections" in text
    assert "Nonready earlier campaigns" in text and "c1 (incomplete)" in text
    assert "unfinished lead | disposition: unresolved" in text
    assert ("dead end | disposition: rejected | applicability: unknown | "
            "reason: license forbids reuse") in text
    assert "unfinished lead | disposition: unresolved | reason" not in text
    # Historical execution and source IDs never reach the prompt text.
    assert "exec_000007" not in text and "src_000001" not in text


def test_history_carries_no_run_source_or_execution_ids(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        out = _save(tmp_path, "c1", {"seed": "one"})
        output = _output(
            "c1", brief_sha,
            _seed([_material("case", "primary", evidence_indices=[0])],
                  [{"run_id": "run-c1", "source_id": "src_000001", "quote": "q", "claim": "c"}]),
            envelopes=[_envelope("run-c1", established="observed", directions=[
                {"direction": "lead", "disposition": "investigated",
                 "source_ids": ["src_000001"], "execution_ids": ["exec_000009"]},
            ])],
        )
        record_campaign_summary(output, catalog=cat, output_path=out, verified=True)
        history = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c2")
    dumped = json.dumps(history)
    assert "exec_000009" not in dumped
    assert "src_000001" not in dumped and "run-c1" not in dumped
    # Identities stay with the direction for grouping and screening; applicability defaults to
    # unknown; the investigation link is positional and carries no run ID.
    assert history["prior_campaigns"][0]["directions"] == [
        {"direction": "lead", "researcher_disposition": "investigated",
         "applicability": "unknown",
         "source_identities": ["https://github.com/org/repo/issues/42"],
         "investigation_index": 0, "final_seed_relation": "primary"}
    ]


def test_history_text_consolidates_directions_without_newest_wins(tmp_path):
    # V5.1 memory refinement Section 7.1: different dispositions for the same wording both
    # survive; a repeated identical record is compacted with its occurrence count.
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        for cid, disposition in (("c1", "investigated"), ("c2", "rejected"), ("c4", "rejected")):
            _campaign(cat, cid, {})
            output = _output(
                cid, brief_sha, _seed([], [], status="incomplete_budget"),
                envelopes=[_envelope(f"run-{cid}", directions=[
                    {"direction": "Same Lead", "disposition": disposition},
                ])],
            )
            record_campaign_summary(output, catalog=cat, output_path=tmp_path / f"{cid}.json",
                                    verified=False)
        history = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c3")
    text = format_same_brief_history(history)
    # Each campaign's candidate also appears nested under its investigation. Only the
    # consolidated lines (which start with "- [") are the cumulative view being checked here.
    lead_lines = [
        line for line in text.splitlines() if line.startswith("- [") and "Same Lead" in line
    ]
    # Source-free leads are never merged across campaigns, so each campaign keeps its own line.
    assert len(lead_lines) == 3
    assert ("[c1; 1 occurrence(s)] Same Lead | disposition: investigated | "
            "applicability: unknown") in text
    assert ("[c2; 1 occurrence(s)] Same Lead | disposition: rejected | "
            "applicability: unknown") in text
    assert ("[c4; 1 occurrence(s)] Same Lead | disposition: rejected | "
            "applicability: unknown") in text


def test_supervisor_kickoff_receives_the_same_brief_history(tmp_path, vpp_campaign):  # noqa: F811
    history = {
        "schema": HISTORY_SCHEMA,
        "brief_sha256": canonical_brief_sha256(VPP),
        "prior_campaigns": [
            {
                "campaign_id": "camp-old",
                "status": "ready",
                "materials": [{
                    "material_id": "case",
                    "description": "Upstream reproduction case",
                    "identities": ["https://example.org/repo/case"],
                }],
                "directions": [{
                    "direction": "prior lead", "researcher_disposition": "rejected",
                    "reason": "version mismatch", "final_seed_relation": "primary",
                }],
                "observations": [],
            }
        ],
        "rejected": [],
    }
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Establish VPP train/eval mechanism."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
        same_brief_history=history,
    )
    opening = json.loads(_user_texts(out)[0])
    assert "Upstream reproduction case" in opening["same_brief_history"]
    lead = "prior lead | disposition: rejected | applicability: unknown | reason: version mismatch"
    assert lead in opening["same_brief_history"]
    assert out["result"]["same_brief_history"]["prior_campaign_ids"] == ["camp-old"]


def test_researcher_context_keeps_history_even_when_run_summaries_fill_the_budget():
    heavy = [
        {
            "run_id": f"run-{i}",
            "status": "completed",
            "brief": "b" * 250,
            "investigation_summary": {
                "examined": ["x" * 200] * 4,
                "established": "e" * 500,
                "limitations": "l" * 500,
            },
        }
        for i in range(8)
    ]
    history_text = "SAME-BRIEF HISTORY (navigation guidance only)\n- lead ZZ-MARKER"
    text = format_campaign_context(
        attempts_used=8,
        attempts_max=10,
        prior_envelopes=heavy,
        same_brief_history_text=history_text,
    )
    assert "ZZ-MARKER" in text
    assert text.endswith(history_text)


CASE_43_URL = "https://github.com/org/repo/issues/43"


def _ready_with(cid, brief_sha, materials, evidence, artifacts=(), envelopes=()):
    return _output(cid, brief_sha, _seed(materials, evidence, artifacts=artifacts),
                   envelopes=envelopes)


def _diversity_case(tmp_path, *, c2_sources, c2_materials, c2_evidence, c2_artifacts=(),
                    c2_envelopes=(), c2_status="ready", c2_verified=True):
    """Campaign c1 is a prior ready case at CASE_URL; c2 is the campaign under assessment."""
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        out1 = _save(tmp_path, "c1", {"id": "c1"})
        record_campaign_summary(
            _ready_case_output("c1", brief_sha), catalog=cat, output_path=out1, verified=True
        )
        history = build_same_brief_history(cat, brief_sha256=brief_sha, exclude_campaign_id="c2")
        _campaign(cat, "c2", c2_sources)
        output = _output("c2", brief_sha,
                         _seed(c2_materials, c2_evidence, artifacts=c2_artifacts,
                               status=c2_status),
                         envelopes=c2_envelopes)
        out2 = _save(tmp_path, "c2", {"id": "c2"})
        summary = record_campaign_summary(output, catalog=cat, output_path=out2,
                                          verified=c2_verified, supplied_history=history)
    return summary["diversity"]


def _primary_at(evidence_index=0, mid="case"):
    return _material(mid, "primary", evidence_indices=[evidence_index],
                     intended_use="supplies the fixture")


def test_diversity_is_not_evaluated_without_supplied_history(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c2", {"src_000001": CASE_URL})
        output = _ready_case_output("c2", brief_sha)
        out = _save(tmp_path, "c2", {"id": "c2"})
        summary = record_campaign_summary(output, catalog=cat, output_path=out, verified=True)
    assert summary["diversity"]["label"] == "not_evaluated"
    assert "no prior ready selection" in summary["diversity"]["rationale"]


def test_diversity_is_not_evaluated_for_a_nonready_campaign(tmp_path):
    diversity = _diversity_case(
        tmp_path, c2_sources={"src_000001": OTHER_URL},
        c2_materials=[_primary_at()],
        c2_evidence=[{"run_id": "run-c2", "source_id": "src_000001", "quote": "q", "claim": "c"}],
        c2_artifacts=[{"artifact_id": "a", "material_id": "case", "description": "d"}],
        c2_status="incomplete_budget", c2_verified=False,
    )
    assert diversity["label"] == "not_evaluated"


def test_diversity_new_locator_is_ambiguous_and_never_distinct(tmp_path):
    # Same repository, different issue, with a linked artifact. Deterministic code still
    # reports only a candidate for distinctiveness (V5.1 memory refinement Section 10).
    diversity = _diversity_case(
        tmp_path,
        c2_sources={"src_000001": CASE_43_URL},
        c2_materials=[_primary_at()],
        c2_evidence=[{"run_id": "run-c2", "source_id": "src_000001", "quote": "q", "claim": "c"}],
        c2_artifacts=[{"artifact_id": "a", "material_id": "case", "description": "d"}],
    )
    assert diversity["label"] == "ambiguous"
    assert diversity["materials"][0]["identity_relation"] == "unseen_primary_locator"
    assert diversity["materials"][0]["semantic_distinctiveness"] == "not_assessed"
    assert diversity["label"] != "distinct"


def test_diversity_mirror_of_the_prior_case_is_known_overlap_not_distinct(tmp_path):
    diversity = _diversity_case(
        tmp_path,
        c2_sources={"src_000001": MIRROR_URL},
        c2_materials=[_primary_at()],
        c2_evidence=[{"run_id": "run-c2", "source_id": "src_000001", "quote": "q", "claim": "c"}],
        c2_artifacts=[{"artifact_id": "a", "material_id": "case", "description": "d"}],
    )
    assert diversity["label"] == "insufficient_alternatives_established"
    assert diversity["materials"][0]["identity_relation"] == "known_primary_overlap"


def test_diversity_reused_when_a_qualifying_alternative_was_investigated(tmp_path):
    diversity = _diversity_case(
        tmp_path,
        c2_sources={"src_000001": CASE_URL, "src_000002": OTHER_URL},
        c2_materials=[_primary_at()],
        c2_evidence=[{"run_id": "run-c2", "source_id": "src_000001", "quote": "q", "claim": "c"}],
        c2_artifacts=[{"artifact_id": "a", "material_id": "case", "description": "d"}],
        c2_envelopes=[_envelope("run-c2", directions=[
            {"direction": "other guide", "disposition": "investigated",
             "applicability": "supported",
             "reason": "applies to the same mechanism", "source_ids": ["src_000002"]},
        ])],
    )
    assert diversity["label"] == "reused"
    assert diversity["qualifying_alternatives"] == 1


@pytest.mark.parametrize("direction", [
    # reason-only: no applicability at all is read as unknown and never qualifies
    {"direction": "other guide", "disposition": "investigated",
     "reason": "applies to the same mechanism", "source_ids": ["src_000002"]},
    {"direction": "other guide", "disposition": "investigated", "applicability": "unknown",
     "reason": "applies to the same mechanism", "source_ids": ["src_000002"]},
    {"direction": "other guide", "disposition": "investigated", "applicability": "incompatible",
     "reason": "wrong architecture", "source_ids": ["src_000002"]},
    # supported without a nonblank reason
    {"direction": "other guide", "disposition": "investigated", "applicability": "supported",
     "source_ids": ["src_000002"]},
    {"direction": "other guide", "disposition": "investigated", "applicability": "supported",
     "reason": "   ", "source_ids": ["src_000002"]},
    # supported and reasoned but without any resolved source identity
    {"direction": "other guide", "disposition": "investigated", "applicability": "supported",
     "reason": "applies to the same mechanism"},
    # supported but the only identity is the prior primary locator itself
    {"direction": "same case", "disposition": "investigated", "applicability": "supported",
     "reason": "re-checked the prior case", "source_ids": ["src_000001"]},
    # a rejected or unresolved disposition never qualifies, even when supported
    {"direction": "other guide", "disposition": "rejected", "applicability": "supported",
     "reason": "applies to the same mechanism", "source_ids": ["src_000002"]},
    {"direction": "other guide", "disposition": "unresolved", "applicability": "supported",
     "reason": "applies to the same mechanism", "source_ids": ["src_000002"]},
])
def test_diversity_non_qualifying_alternatives_keep_insufficient_label(tmp_path, direction):
    diversity = _diversity_case(
        tmp_path,
        c2_sources={"src_000001": CASE_URL, "src_000002": OTHER_URL},
        c2_materials=[_primary_at()],
        c2_evidence=[{"run_id": "run-c2", "source_id": "src_000001", "quote": "q", "claim": "c"}],
        c2_artifacts=[{"artifact_id": "a", "material_id": "case", "description": "d"}],
        c2_envelopes=[_envelope("run-c2", directions=[direction])],
    )
    assert diversity["label"] == "insufficient_alternatives_established"
    assert diversity["qualifying_alternatives"] == 0


def test_direction_applicability_round_trips_and_defaults_to_unknown(tmp_path):
    from search_agent.directions import normalize_directions

    raw = [
        {"direction": "a", "disposition": "investigated", "applicability": "supported",
         "reason": "r"},
        {"direction": "b", "disposition": "investigated", "applicability": "bogus"},
        {"direction": "c", "disposition": "investigated"},
    ]
    normalized = normalize_directions(raw)
    assert normalized[0]["applicability"] == "supported"
    assert "applicability" not in normalized[1]
    assert "applicability" not in normalized[2]
    assert "reason" not in normalized[2]  # no invented reason

    diversity = _diversity_case(
        tmp_path,
        c2_sources={"src_000001": CASE_URL, "src_000002": OTHER_URL},
        c2_materials=[_primary_at()],
        c2_evidence=[{"run_id": "run-c2", "source_id": "src_000001", "quote": "q", "claim": "c"}],
        c2_artifacts=[{"artifact_id": "a", "material_id": "case", "description": "d"}],
        c2_envelopes=[_envelope("run-c2", directions=[raw[0] | {"source_ids": ["src_000002"]}])],
    )
    assert diversity["label"] == "reused"


def test_diversity_rejected_unseen_candidate_is_not_a_qualifying_alternative(tmp_path):
    # M15: an unseen URL with a recorded incompatibility is not an alternative.
    diversity = _diversity_case(
        tmp_path,
        c2_sources={"src_000001": CASE_URL, "src_000002": OTHER_URL},
        c2_materials=[_primary_at()],
        c2_evidence=[{"run_id": "run-c2", "source_id": "src_000001", "quote": "q", "claim": "c"}],
        c2_artifacts=[{"artifact_id": "a", "material_id": "case", "description": "d"}],
        c2_envelopes=[_envelope("run-c2", directions=[
            {"direction": "other guide", "disposition": "rejected", "reason": "generic",
             "source_ids": ["src_000002"]},
        ])],
    )
    assert diversity["label"] == "insufficient_alternatives_established"
    assert diversity["qualifying_alternatives"] == 0


def test_diversity_is_unresolved_for_a_primary_material_without_designation(tmp_path):
    diversity = _diversity_case(
        tmp_path,
        c2_sources={"src_000001": CASE_URL},
        c2_materials=[_material("case", "primary", evidence_indices=[0],
                                primary_evidence_indices=[])],
        c2_evidence=[{"run_id": "run-c2", "source_id": "src_000001", "quote": "q", "claim": "c"}],
    )
    # Supporting evidence is never promoted to primary identity without a designation.
    assert diversity["label"] == "ambiguous"
    assert diversity["materials"][0]["identity_relation"] == "unresolved_identity"
    assert diversity["materials"][0]["supporting_source_identities"] == [
        canonical_source_identity(CASE_URL)
    ]


def test_diversity_is_unresolved_when_the_designated_evidence_has_no_identity(tmp_path):
    diversity = _diversity_case(
        tmp_path,
        c2_sources={},
        c2_materials=[_primary_at(evidence_index=0)],
        c2_evidence=[],
        c2_artifacts=[{"artifact_id": "a", "material_id": "case", "description": "d"}],
    )
    assert diversity["label"] == "ambiguous"
    assert diversity["materials"][0]["identity_relation"] == "unresolved_identity"


def test_diversity_ignores_shared_background_references(tmp_path):
    background = _material("guide", "background", evidence_indices=[0],
                           intended_use="framework documentation")
    diversity = _diversity_case(
        tmp_path,
        c2_sources={"src_000001": CASE_URL},
        c2_materials=[background],
        c2_evidence=[{"run_id": "run-c2", "source_id": "src_000001", "quote": "q", "claim": "c"}],
        c2_artifacts=[{"artifact_id": "a", "material_id": "guide", "description": "d"}],
    )
    # Background alone never establishes a primary identity, so there is no comparison baseline.
    assert diversity["materials"] == []
    assert diversity["label"] == "not_evaluated"


def test_saved_output_digest_matches_recorded_digest(tmp_path):
    brief_sha = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        out = _save(tmp_path, "c1", {"seed": "one"})
        record_campaign_summary(_ready_case_output("c1", brief_sha), catalog=cat,
                                output_path=out, verified=True)
        row = cat.list_campaign_outcomes(brief_sha)[0]
    assert row["output_sha256"] == file_sha256(out)


# ---------------------------------------------------------------- handoff directions


def test_v5_submit_carries_directions_into_the_result_and_the_run_envelope(tmp_path):
    steps = [(
        "submit",
        {
            "findings": [],
            "local_probes": [],
            "investigation_summary": {
                "examined": ["upstream release notes"],
                "established": "",
                "limitations": "none",
                "directions": [
                    {"direction": "lead A", "disposition": "rejected",
                     "reason": "wrong version"},
                    {"direction": "lead B", "disposition": "unresolved"},
                ],
            },
        },
    )]
    result = research(
        "Probe the mechanism",
        out_dir=tmp_path,
        model="fake",
        client=ScriptedModel(steps),
        purpose="evidence_collection",
        planner_brief=load_brief("vpp-training"),
        auto_embedder=False,
    )
    directions = result["investigation_summary"]["directions"]
    assert [d["disposition"] for d in directions] == ["rejected", "unresolved"]
    assert "reason" not in directions[1]  # no reason recorded means none is invented
    envelope = build_run_outcome(
        brief="Probe the mechanism", run_id=result["run_id"], out_dir=tmp_path, result=result
    )
    assert envelope["investigation_summary"]["directions"][0]["reason"] == "wrong version"


def test_findings_schema_rejects_an_unknown_direction_disposition():
    schema = load_findings_schema("5.1")
    bad = {
        "findings": [],
        "local_probes": [],
        "investigation_summary": {
            "examined": [],
            "established": "",
            "limitations": "",
            "directions": [{"direction": "x", "disposition": "maybe"}],
        },
    }
    errors = list(jsonschema.Draft7Validator(schema).iter_errors(bad))
    assert errors, "an unknown disposition must fail schema validation"
    # directions is optional: omitting it is valid.
    del bad["investigation_summary"]["directions"]
    assert not list(jsonschema.Draft7Validator(schema).iter_errors(bad))


def test_a_real_validated_campaign_output_is_recorded_as_ready_history(tmp_path, vpp_campaign):  # noqa: F811
    """End to end on the real supervisor output shape (not a hand-built dict).

    Regression: the recorder once read top-level keys that exist only under ``result``, so no
    real campaign was ever recorded and history stayed empty.
    """
    out = _run(
        tmp_path,
        vpp_campaign,
        [
            [("conduct_research", {"brief": "Establish VPP train/eval mechanism."})],
            [(DRAFT_TOOL, vpp_campaign.good)],
            [(REVIEW_TOOL, _review(1, "pass"))],
            [(FINISH_TOOL, FINISH_REF_1)],
        ],
    )
    assert out["validated"] is True
    path = tmp_path / "real.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    brief_sha = canonical_brief_sha256(VPP)
    with CampaignCatalog(vpp_campaign.campaigns_dir) as cat:
        summary = record_campaign_summary(out, catalog=cat, output_path=path, verified=True)
        assert summary is not None
        assert summary["outcome_status"] == "ready"
        assert summary["research_runs"] == 1
        history = build_same_brief_history(cat, brief_sha256=brief_sha,
                                           exclude_campaign_id="someone-else")
    recorded = [e for e in history["prior_campaigns"] if e["campaign_id"] == "camp-v5"]
    assert recorded and recorded[0]["status"] == "ready"
