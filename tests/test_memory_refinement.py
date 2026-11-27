"""Deterministic tests for the V5.1 campaign-memory refinement (see
V5_1_CAMPAIGN_MEMORY_REFINEMENT.md). Identifiers such as M07 refer to its Section 12.1 table.

No provider, Docker daemon or network access is used.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from search_agent.finish import validate_finish_payload
from search_agent.history import (
    assess_diversity,
    build_same_brief_history,
    canonical_source_identity,
    file_sha256,
    primary_material_summary,
)
from search_agent.planner import canonical_brief_sha256
from tests.brief_fixtures import load_brief
from tests.test_v5bc_contract import _v5_payload
from tests.test_v51_history import (
    CASE_URL,
    OTHER_URL,
    _campaign,
    _catalog,
    _envelope,
    _output,
    _seed,
    record_campaign_summary,
)

VPP = load_brief("vpp-training")

NEW_CASE_URL = "https://github.com/org/repo/issues/43"
OTHER_CASE_URL = "https://example.net/implementation-b"

EVIDENCE_TWO = [
    {"run_id": "run-a", "source_id": "src_000001", "quote": "first quote", "claim": "c1"},
    {"run_id": "run-a", "source_id": "src_000002", "quote": "second quote", "claim": "c2"},
]


def _mat(mid: str, role: str | None = None, *, evidence_indices=None, **extra) -> dict:
    """Material fixture. A primary material designates all its evidence unless overridden."""
    row = {
        "material_id": mid,
        "description": f"material {mid}",
        "origin": "external_reference",
        "visibility": "author_only",
        "intended_use": "informs a construction choice",
    }
    if role is not None:
        row["research_role"] = role
    if evidence_indices is not None:
        row["evidence_indices"] = list(evidence_indices)
        if role == "primary":
            row["primary_evidence_indices"] = list(evidence_indices)
    row.update(extra)
    return row


def _ev(cid: str, source_id: str) -> dict:
    return {"run_id": f"run-{cid}", "source_id": source_id, "quote": "q", "claim": "c"}


def _pair(tmp_path, *, c1, c2, c2_envelopes=()):
    """Prior verified ready campaign c1, then current campaign c2. Each is a
    ``(sources, materials, evidence)`` triple. Returns c2's recorded summary."""
    brief = canonical_brief_sha256(VPP)
    with _catalog(tmp_path) as cat:
        sources1, materials1, evidence1 = c1
        _campaign(cat, "c1", sources1)
        record_campaign_summary(
            _output("c1", brief, _seed(materials1, evidence1)),
            catalog=cat, output_path=tmp_path / "c1.json", verified=True,
        )
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c2")
        sources2, materials2, evidence2 = c2
        _campaign(cat, "c2", sources2)
        return record_campaign_summary(
            _output("c2", brief, _seed(materials2, evidence2), envelopes=c2_envelopes),
            catalog=cat, output_path=tmp_path / "c2.json", verified=True,
            supplied_history=history,
        )


# ---------------------------------------------------------------- M07 primary designation


def _errors(materials, evidence=EVIDENCE_TWO):
    payload = _v5_payload(VPP, materials=materials, evidence=evidence)
    return validate_finish_payload(payload, planner_brief=VPP)


def test_valid_primary_designation_is_accepted():
    errors = _errors([
        _mat("case", "primary", evidence_indices=[0, 1], primary_evidence_indices=[0]),
    ])
    assert not [e for e in errors if "primary_evidence_indices" in e]


def test_primary_designation_must_be_a_subset_of_the_material_evidence():
    errors = _errors([
        _mat("case", "primary", evidence_indices=[0], primary_evidence_indices=[1]),
    ])
    assert any("primary_evidence_indices [1] are not listed" in e for e in errors)


def test_primary_designation_out_of_bounds_is_rejected():
    errors = _errors([
        _mat("case", "primary", evidence_indices=[0, 1], primary_evidence_indices=[7]),
    ])
    assert any("evidence[7]" in e for e in errors)


def test_primary_designation_duplicates_are_rejected():
    errors = _errors([
        _mat("case", "primary", evidence_indices=[0, 1], primary_evidence_indices=[0, 0]),
    ])
    # uniqueItems in the schema rejects this before semantic checks run.
    assert any("non-unique" in e or "duplicate" in e for e in errors)


def test_nonempty_designation_on_background_or_constructed_is_rejected():
    for role in ("background", "constructed"):
        errors = _errors([
            _mat("guide", role, evidence_indices=[0], primary_evidence_indices=[0]),
        ])
        assert any(f"research_role={role!r}" in e for e in errors), role


def test_empty_designation_on_background_is_allowed():
    errors = _errors([
        _mat("guide", "background", evidence_indices=[0], primary_evidence_indices=[]),
    ])
    assert not [e for e in errors if "primary_evidence_indices" in e]


def test_designation_must_be_integers_per_schema():
    errors = _errors([
        _mat("case", "primary", evidence_indices=[0], primary_evidence_indices=["0"]),
    ])
    assert errors, "a non-integer designation must fail schema validation"


# ---------------------------------------------------------------- M08 absent designation


def test_absent_designation_remains_valid_for_primary_material():
    material = _mat("case", "primary", evidence_indices=[0])
    material.pop("primary_evidence_indices")  # absent, not null
    errors = _errors([material])
    assert not [e for e in errors if "primary_evidence_indices" in e]


def test_probe_only_primary_material_needs_no_designation():
    payload = _v5_payload(
        VPP,
        materials=[_mat("probe-case", "primary", probe_indices=[0])],
        local_probes=[{
            "execution_id": "exec_000001",
            "output_quote": "ok",
            "claim": "observed locally",
            "limitations": ["sandbox only"],
            "run_id": "run-a",
        }],
    )
    errors = validate_finish_payload(payload, planner_brief=VPP)
    assert not [e for e in errors if "primary_evidence_indices" in e]


# ------------------------------------------------- identity and diversity (M06, M09-M16)


def test_m06_new_primary_locator_without_artifacts_is_reported_without_an_artifact_gate(tmp_path):
    summary = _pair(
        tmp_path,
        c1=({"src_000001": CASE_URL}, [_mat("case", "primary", evidence_indices=[0])],
            [_ev("c1", "src_000001")]),
        c2=({"src_000001": NEW_CASE_URL},
            [_mat("case", "primary", evidence_indices=[0], intended_use="supplies fixture")],
            [_ev("c2", "src_000001")]),
    )
    assert summary["outcome_status"] == "ready"
    assert summary["selected_primary_materials"][0]["artifacts"] == []
    assert summary["diversity"]["materials"][0]["identity_relation"] == "unseen_primary_locator"
    assert summary["diversity"]["label"] == "ambiguous"
    assert "artifact" not in summary["diversity"]["rationale"]


def test_m09_distinct_primary_cases_sharing_background_do_not_overlap(tmp_path):
    summary = _pair(
        tmp_path,
        c1=({"src_000001": CASE_URL, "src_000002": OTHER_URL},
            [_mat("case", "primary", evidence_indices=[0, 1], primary_evidence_indices=[0])],
            [_ev("c1", "src_000001"), _ev("c1", "src_000002")]),
        c2=({"src_000001": OTHER_CASE_URL, "src_000002": OTHER_URL},
            [_mat("case", "primary", evidence_indices=[0, 1], primary_evidence_indices=[0])],
            [_ev("c2", "src_000001"), _ev("c2", "src_000002")]),
    )
    relation = summary["diversity"]["materials"][0]
    assert relation["identity_relation"] == "unseen_primary_locator"
    assert relation["primary_source_identities"] == [canonical_source_identity(OTHER_CASE_URL)]
    assert relation["supporting_source_identities"] == [canonical_source_identity(OTHER_URL)]


def test_m10_locator_spelling_overlaps_but_meaningful_revisions_do_not():
    same = canonical_source_identity
    assert same("https://www.GitHub.com/org/repo/issues/42/?utm_source=x#c") == same(CASE_URL)
    assert same("https://a.example:443/x/") == same("https://A.example/x")
    assert same("https://a.example/x?ref_src=tw") == same("https://a.example/x")
    # Revisions and refs are real locator differences and must not collapse.
    assert same("https://github.com/o/r/blob/v1/x.md") != same("https://github.com/o/r/blob/v2/x.md")
    assert same("https://a.example/x?ref=v1") != same("https://a.example/x?ref=v2")


def test_m11_case_different_locator_is_a_candidate_not_a_claimed_equivalence(tmp_path):
    summary = _pair(
        tmp_path,
        c1=({"src_000001": CASE_URL}, [_mat("case", "primary", evidence_indices=[0])],
            [_ev("c1", "src_000001")]),
        c2=({"src_000001": "https://github.com/Org/Repo/issues/42"},
            [_mat("case", "primary", evidence_indices=[0])],
            [_ev("c2", "src_000001")]),
    )
    assert summary["diversity"]["materials"][0]["identity_relation"] == "unseen_primary_locator"
    assert summary["diversity"]["label"] == "ambiguous"


def test_m12_direction_citing_only_background_of_a_primary_case_is_not_primary(tmp_path):
    summary = _pair(
        tmp_path,
        c1=({"src_000001": CASE_URL}, [_mat("case", "primary", evidence_indices=[0])],
            [_ev("c1", "src_000001")]),
        c2=({"src_000001": CASE_URL, "src_000002": OTHER_URL},
            [_mat("case", "primary", evidence_indices=[0, 1], primary_evidence_indices=[0])],
            [_ev("c2", "src_000001"), _ev("c2", "src_000002")]),
        c2_envelopes=[_envelope("run-c2", established="fact", directions=[
            {"direction": "shared guide", "disposition": "investigated",
             "reason": "background framework", "source_ids": ["src_000002"]},
            {"direction": "the case", "disposition": "selected",
             "reason": "primary case", "source_ids": ["src_000001"]},
        ])],
    )
    by_direction = {item["direction"]: item for item in summary["directions"]}
    assert by_direction["shared guide"]["final_seed_relation"] == "non_primary_in_seed"
    assert by_direction["the case"]["final_seed_relation"] == "primary"


def test_undesignated_primary_material_makes_its_sources_unknown_not_primary(tmp_path):
    summary = _pair(
        tmp_path,
        c1=({"src_000001": CASE_URL}, [_mat("case", "primary", evidence_indices=[0])],
            [_ev("c1", "src_000001")]),
        c2=({"src_000001": CASE_URL},
            [_mat("case", "primary", evidence_indices=[0], primary_evidence_indices=[])],
            [_ev("c2", "src_000001")]),
        c2_envelopes=[_envelope("run-c2", directions=[
            {"direction": "the case", "disposition": "investigated",
             "reason": "unclear", "source_ids": ["src_000001"]},
        ])],
    )
    assert summary["directions"][0]["final_seed_relation"] == "unknown"
    assert summary["diversity"]["materials"][0]["identity_relation"] == "unresolved_identity"


def test_m16_decorative_intended_use_never_yields_a_distinct_label(tmp_path):
    summary = _pair(
        tmp_path,
        c1=({"src_000001": CASE_URL}, [_mat("case", "primary", evidence_indices=[0])],
            [_ev("c1", "src_000001")]),
        c2=({"src_000001": OTHER_CASE_URL},
            [_mat("case", "primary", evidence_indices=[0], intended_use="General context.")],
            [_ev("c2", "src_000001")]),
    )
    assert summary["diversity"]["label"] == "ambiguous"
    assert summary["diversity"]["label"] != "distinct"


def test_probe_only_primary_material_has_unresolved_identity_not_a_fabricated_one(tmp_path):
    summary = _pair(
        tmp_path,
        c1=({"src_000001": CASE_URL}, [_mat("case", "primary", evidence_indices=[0])],
            [_ev("c1", "src_000001")]),
        c2=({}, [_mat("probe-case", "primary", probe_indices=[0])], []),
    )
    relation = summary["diversity"]["materials"][0]
    assert relation["identity_relation"] == "unresolved_identity"
    assert relation["primary_source_identities"] == []
    assert summary["diversity"]["label"] == "ambiguous"


def test_no_deterministic_path_emits_distinct_for_any_material_mix():
    prior = {"schema": "x", "prior_campaigns": [{
        "campaign_id": "c1", "status": "ready",
        "materials": [{"identities": [canonical_source_identity(CASE_URL)]}],
        "directions": [],
    }]}
    identity_sets = [
        [], [canonical_source_identity(CASE_URL)], [canonical_source_identity(NEW_CASE_URL)],
        [canonical_source_identity(CASE_URL), canonical_source_identity(NEW_CASE_URL)],
    ]
    directions = [
        [],
        [{"researcher_disposition": "investigated", "reason": "r",
          "source_identities": [canonical_source_identity(NEW_CASE_URL)]}],
    ]
    for identities in identity_sets:
        for direction in directions:
            summary = {
                "outcome_status": "ready",
                "selected_primary_materials": [{
                    "material_id": "m", "identities": identities, "supporting_identities": [],
                    "intended_use": "use", "artifacts": [{"artifact_id": "a"}],
                }],
                "directions": direction,
            }
            assert assess_diversity(summary, supplied_history=prior)["label"] != "distinct"


def test_primary_material_summary_splits_primary_and_supporting_identities(tmp_path):
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c2", {"src_000001": CASE_URL, "src_000002": OTHER_URL})
        seed = {
            "materials": [_mat("case", "primary", evidence_indices=[0, 1],
                               primary_evidence_indices=[0])],
            "evidence": [_ev("c2", "src_000001"), _ev("c2", "src_000002")],
            "artifacts": [],
        }
        rows = primary_material_summary(seed, cat, "c2")
    assert rows[0]["identities"] == [canonical_source_identity(CASE_URL)]
    assert rows[0]["supporting_identities"] == [canonical_source_identity(OTHER_URL)]


# ---------------------------------------------------------------- memory write (M01-M05, M17-M19)


def _brief() -> str:
    return canonical_brief_sha256(VPP)


def test_m02_investigations_keep_examined_established_and_limitations(tmp_path):
    brief = _brief()
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c2", {"src_000001": CASE_URL})
        output = _output(
            "c2", brief,
            _seed([_mat("case", "primary", evidence_indices=[0])], [_ev("c2", "src_000001")]),
            envelopes=[_envelope("run-c2", established="X tracks virtual-stage ownership.",
                                 directions=[])],
        )
        summary = record_campaign_summary(output, catalog=cat, output_path=tmp_path / "c2.json",
                                          verified=True)
    (investigation,) = summary["investigations"]
    assert investigation["run_id"] == "run-c2"
    assert investigation["handoff_reported"] is True
    assert investigation["examined"] == ["inspected"]
    assert investigation["established"] == "X tracks virtual-stage ownership."
    assert investigation["limitations"] == "none"


def test_m03_failed_run_without_handoff_invents_no_findings_or_reasons(tmp_path):
    brief = _brief()
    failed = {"run_id": "run-c2", "status": "failed", "brief": "mission", "findings": []}
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c2", {})
        output = _output("c2", brief, _seed([], []), envelopes=[failed])
        summary = record_campaign_summary(output, catalog=cat, output_path=tmp_path / "c2.json",
                                          verified=False)
    (investigation,) = summary["investigations"]
    assert investigation["handoff_reported"] is False
    assert investigation["established"] == ""
    assert investigation["examined"] == []
    assert summary["directions"] == []
    assert "omissions" not in summary


def test_m04_researcher_selected_but_absent_from_final_seed_is_not_rejected(tmp_path):
    brief = _brief()
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c2", {"src_000001": CASE_URL, "src_000002": OTHER_CASE_URL})
        output = _output(
            "c2", brief,
            _seed([_mat("case", "primary", evidence_indices=[0])], [_ev("c2", "src_000001")]),
            envelopes=[_envelope("run-c2", directions=[
                {"direction": "other implementation", "disposition": "selected",
                 "reason": "strong fit", "source_ids": ["src_000002"]},
            ])],
        )
        summary = record_campaign_summary(output, catalog=cat, output_path=tmp_path / "c2.json",
                                          verified=True)
    entry = summary["directions"][0]
    assert entry["researcher_disposition"] == "selected"
    assert entry["final_seed_relation"] == "not_in_final_seed"
    assert summary["selected_primary_materials"][0]["identities"] == [
        canonical_source_identity(CASE_URL)
    ]


def test_m05_nonready_useful_leads_are_stored_as_drafts_not_selections(tmp_path):
    brief = _brief()
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        output = _output(
            "c1", brief,
            _seed([_mat("case", "primary", evidence_indices=[0])], [_ev("c1", "src_000001")],
                  status="incomplete_budget"),
            envelopes=[_envelope("run-c1", established="promising", directions=[
                {"direction": "lead", "disposition": "investigated",
                 "source_ids": ["src_000001"]},
            ])],
        )
        summary = record_campaign_summary(output, catalog=cat, output_path=tmp_path / "c1.json",
                                          verified=False)
        assert summary["outcome_status"] != "ready"
        assert "selected_primary_materials" not in summary
        assert summary["draft_candidates"][0]["identities"] == [canonical_source_identity(CASE_URL)]
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    entry = history["prior_campaigns"][0]
    assert entry["materials"] == []
    assert entry["directions"][0]["direction"] == "lead"


def test_m17_empty_history_is_normal(tmp_path):
    with _catalog(tmp_path) as cat:
        history = build_same_brief_history(cat, brief_sha256=_brief(), exclude_campaign_id="c1")
    assert history["prior_campaigns"] == []
    assert history["rejected"] == []


def _two_ready_campaigns(tmp_path):
    brief = _brief()
    cat = _catalog(tmp_path)
    for cid in ("c1", "c2"):
        _campaign(cat, cid, {"src_000001": CASE_URL if cid == "c1" else OTHER_CASE_URL})
        output = _output(
            cid, brief,
            _seed([_mat("case", "primary", evidence_indices=[0])], [_ev(cid, "src_000001")]),
        )
        record_campaign_summary(output, catalog=cat, output_path=tmp_path / f"{cid}.json",
                                verified=True)
    return cat, brief


def test_m18_inconsistent_redundant_status_or_materials_is_rejected(tmp_path):
    cat, brief = _two_ready_campaigns(tmp_path)
    with cat:
        cat._conn.execute(
            "UPDATE campaign_outcomes SET materials_json = '[]' WHERE campaign_id = 'c1'"
        )
        cat._conn.execute("UPDATE campaign_outcomes SET status = 'failed' WHERE campaign_id = 'c2'")
        cat._conn.commit()
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    reasons = {row["campaign_id"]: row["reason"] for row in history["rejected"]}
    assert "redundant materials" in reasons["c1"]
    assert "status disagrees" in reasons["c2"]
    assert history["prior_campaigns"] == []


def test_m19_malformed_summary_row_is_isolated_and_valid_rows_remain(tmp_path):
    cat, brief = _two_ready_campaigns(tmp_path)
    with cat:
        bad = "{not json"
        digest = hashlib.sha256(bad.encode("utf-8")).hexdigest()
        cat._conn.execute(
            "UPDATE campaign_outcomes SET summary_json = ?, summary_sha256 = ? "
            "WHERE campaign_id = 'c1'",
            (bad, digest),
        )
        cat._conn.commit()
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    assert [entry["campaign_id"] for entry in history["prior_campaigns"]] == ["c2"]
    assert history["rejected"][0]["campaign_id"] == "c1"
    assert "not a valid JSON object" in history["rejected"][0]["reason"]


def test_legacy_summary_version_is_excluded_with_a_diagnostic_not_migrated(tmp_path):
    brief = _brief()
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        out = tmp_path / "c1.json"
        output = _output("c1", brief, _seed([], []))
        out.write_text(json.dumps(output), encoding="utf-8")
        cat.record_campaign_outcome(
            campaign_id="c1", brief_sha256=brief, output_path=out,
            output_sha256=file_sha256(out), status="ready", materials=[],
            summary={"schema": "campaign-summary.v1", "campaign_id": "c1",
                     "brief_sha256": brief, "outcome_status": "ready"},
        )
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    assert history["prior_campaigns"] == []
    assert "legacy" in history["rejected"][0]["reason"]


def test_saved_output_with_a_different_identity_is_rejected(tmp_path):
    cat, brief = _two_ready_campaigns(tmp_path)
    with cat:
        # Replace c1's saved file with a valid-looking output for another campaign, then
        # refresh the file digest so only the identity cross-check can catch it.
        other = _output("cX", brief, _seed([], []))
        path = tmp_path / "c1.json"
        path.write_text(json.dumps(other), encoding="utf-8")
        cat._conn.execute(
            "UPDATE campaign_outcomes SET output_sha256 = ? WHERE campaign_id = 'c1'",
            (file_sha256(path),),
        )
        cat._conn.commit()
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    assert [row["campaign_id"] for row in history["rejected"]] == ["c1"]
    assert "identity does not match" in history["rejected"][0]["reason"]


# ------------------------------------------------- cumulative read (M13, M14, M20, M21)


def _record_ready(cat, tmp_path, cid, url, *, brief):
    _campaign(cat, cid, {"src_000001": url})
    output = _output(cid, brief, _seed([_mat("case", "primary", evidence_indices=[0])],
                                       [_ev(cid, "src_000001")]))
    return record_campaign_summary(output, catalog=cat, output_path=tmp_path / f"{cid}.json",
                                   verified=True)


def test_comparison_keeps_every_eligible_campaign_not_a_recent_window(tmp_path):
    brief = _brief()
    with _catalog(tmp_path) as cat:
        for index in range(1, 11):
            _record_ready(cat, tmp_path, f"p{index:02d}", f"https://example.org/case/{index}",
                          brief=brief)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="cur")
    comparison = history["comparison"]
    assert comparison["campaign_count"] == 10
    assert comparison["ready_count"] == 10
    assert len(history["prior_campaigns"]) == 10
    assert len(build_cumulative_view_of(history)["selected_identities"]) == 10


def build_cumulative_view_of(history):
    from search_agent.history import build_cumulative_view

    return build_cumulative_view(history["prior_campaigns"])


def test_oldest_selection_beyond_the_old_window_is_still_a_known_overlap(tmp_path):
    brief = _brief()
    with _catalog(tmp_path) as cat:
        for index in range(1, 11):
            _record_ready(cat, tmp_path, f"p{index:02d}", f"https://example.org/case/{index}",
                          brief=brief)
        # The current campaign reuses the very oldest selection (p01), which a recent-eight
        # window would have forgotten.
        _campaign(cat, "cur", {"src_000001": "https://example.org/case/1"})
        output = _output("cur", brief, _seed(
            [_mat("case", "primary", evidence_indices=[0])], [_ev("cur", "src_000001")]))
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="cur")
        summary = record_campaign_summary(output, catalog=cat,
                                          output_path=tmp_path / "cur.json", verified=True,
                                          supplied_history=history)
    assert summary["diversity"]["materials"][0]["identity_relation"] == "known_primary_overlap"


def test_current_campaign_is_excluded_from_its_own_comparison(tmp_path):
    brief = _brief()
    with _catalog(tmp_path) as cat:
        _record_ready(cat, tmp_path, "cur", CASE_URL, brief=brief)
        _record_ready(cat, tmp_path, "other", OTHER_CASE_URL, brief=brief)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="cur")
    assert history["comparison"]["campaign_ids"] == ["other"]


def test_snapshot_digest_is_stable_for_the_same_set_and_changes_with_membership(tmp_path):
    brief = _brief()
    with _catalog(tmp_path) as cat:
        _record_ready(cat, tmp_path, "p1", CASE_URL, brief=brief)
        first = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="x")
        again = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="x")
        _record_ready(cat, tmp_path, "p2", OTHER_CASE_URL, brief=brief)
        grown = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="x")
    assert first["comparison"]["snapshot_sha256"] == again["comparison"]["snapshot_sha256"]
    assert first["comparison"]["snapshot_sha256"] != grown["comparison"]["snapshot_sha256"]


def test_repeated_identical_investigation_is_compacted_with_provenance():
    from search_agent.history import consolidate_directions

    item = {"direction": "Same Lead", "researcher_disposition": "investigated",
            "reason": "fits", "source_identities": ["https://a.example/x"],
            "final_seed_relation": "no_accepted_seed"}
    prior = [
        {"campaign_id": cid, "status": "incomplete", "directions": [dict(item)]}
        for cid in ("p1", "p2", "p3")
    ]
    (group,) = consolidate_directions(prior)
    assert group["occurrences"] == 3
    assert group["campaign_ids"] == ["p1", "p2", "p3"]
    assert group["reason"] == "fits"


def test_consolidation_keeps_distinct_candidates_dispositions_and_missing_reasons():
    from search_agent.history import consolidate_directions

    base = {"direction": "Interleaved scheduling", "final_seed_relation": "unknown"}
    rows = [
        {**base, "researcher_disposition": "rejected", "reason": "incompatible",
         "source_identities": ["https://a.example/A"]},
        {**base, "researcher_disposition": "investigated",
         "source_identities": ["https://a.example/B"]},
        {**base, "researcher_disposition": "investigated", "reason": "suitable",
         "source_identities": ["https://a.example/B"]},
        {**base, "researcher_disposition": "unresolved", "source_identities": []},
        {**base, "researcher_disposition": "unresolved", "source_identities": []},
    ]
    groups = consolidate_directions([{"campaign_id": "p1", "status": "incomplete",
                                      "directions": rows}])
    # Candidate A, candidate B without reason, candidate B with reason, and two separate
    # source-free leads. Nothing is merged across candidates or across missing/explicit reasons.
    assert len(groups) == 5
    assert {g["researcher_disposition"] for g in groups} == {"rejected", "investigated",
                                                             "unresolved"}


def test_source_free_leads_from_different_campaigns_are_not_merged():
    from search_agent.history import consolidate_directions

    lead = {"direction": "unknown candidate", "researcher_disposition": "unresolved",
            "final_seed_relation": "unknown", "source_identities": []}
    groups = consolidate_directions([
        {"campaign_id": "p1", "status": "incomplete", "directions": [dict(lead)]},
        {"campaign_id": "p2", "status": "incomplete", "directions": [dict(lead)]},
    ])
    assert len(groups) == 2
    assert all(group["occurrences"] == 1 for group in groups)


# ----------------------------------- section-aware rendering and exposure (Sections 8.2, 12.2)


def test_render_reports_exposure_separately_from_the_aggregate_scope(tmp_path):
    from search_agent.history import MAX_DETAILED_CAMPAIGNS, render_same_brief_history

    brief = _brief()
    with _catalog(tmp_path) as cat:
        for index in range(1, 11):
            _record_ready(cat, tmp_path, f"p{index:02d}", f"https://example.org/case/{index}",
                          brief=brief)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="cur")
    rendered = render_same_brief_history(history)
    assert rendered["comparison_campaign_count"] == 10
    assert rendered["prompt_aggregate_scope"] == "all eligible same-brief summaries"
    # Only the most recent ready campaigns get material detail in the prompt.
    assert rendered["prompt_detail_campaign_ids"] == ["p07", "p08", "p09", "p10"][
        -MAX_DETAILED_CAMPAIGNS:
    ]
    assert rendered["omitted_detail_count"] == 10 - MAX_DETAILED_CAMPAIGNS
    # The aggregate identity list still names every eligible selection.
    assert "p01" in rendered["prompt_contributing_campaign_ids"]
    assert set(rendered["prompt_detail_campaign_ids"]) <= set(
        rendered["prompt_contributing_campaign_ids"]
    )


def test_render_never_cuts_a_line_and_is_deterministic(tmp_path):
    from search_agent.history import MAX_HISTORY_TEXT_CHARS, render_same_brief_history

    brief = _brief()
    with _catalog(tmp_path) as cat:
        for index in range(1, 61):
            _record_ready(cat, tmp_path, f"p{index:03d}", f"https://example.org/case/{index}",
                          brief=brief)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="cur")
    first = render_same_brief_history(history)
    second = render_same_brief_history(history)
    assert first["text"] == second["text"]
    assert first["text_sha256"] == second["text_sha256"]
    assert len(first["text"]) <= MAX_HISTORY_TEXT_CHARS
    for line in first["text"].splitlines():
        if line.startswith("- https://"):
            assert " (selected in " in line and line.endswith(")"), line
    assert "more not shown here" in first["text"]
    assert first["omitted_by_section"].get("identities", 0) > 0


def test_scale_300_campaigns_render_within_bounds_with_exact_exposure(tmp_path):
    """Scale check on the final rendered size (V5.1 memory refinement Section 12.2)."""
    from search_agent.history import (
        MAX_DETAILED_CAMPAIGNS,
        MAX_HISTORY_TEXT_CHARS,
        render_same_brief_history,
    )

    brief = _brief()
    total = 300
    with _catalog(tmp_path) as cat:
        for index in range(1, total + 1):
            _record_ready(cat, tmp_path, f"s{index:03d}",
                          f"https://example.org/scale/{index}", brief=brief)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="cur")
    rendered = render_same_brief_history(history)

    assert history["comparison"]["campaign_count"] == total
    assert len(history["prior_campaigns"]) == total  # no recent-N cutoff in the comparison
    assert len(rendered["text"]) <= MAX_HISTORY_TEXT_CHARS
    assert rendered["omitted_detail_count"] == total - MAX_DETAILED_CAMPAIGNS
    assert rendered["prompt_detail_campaign_ids"] == [
        f"s{index:03d}" for index in range(total - MAX_DETAILED_CAMPAIGNS + 1, total + 1)
    ]
    # Every selection is still counted in the comparison even though most are not listed.
    assert "more not shown here" in rendered["text"]
    assert rendered["omitted_by_section"]["identities"] > 0
    cumulative = build_cumulative_view_of(history)["selected_identities"]
    assert len(cumulative) == total
    # The oldest eligible selection is still a known overlap in the cumulative comparison,
    # even though the bounded prompt lists only the most recent campaigns.
    oldest = canonical_source_identity("https://example.org/scale/1")
    assert oldest in {record["identity"] for record in cumulative}
    # The header is always present and states the full eligible count.
    assert f"Prior campaigns for this exact brief: {total}" in rendered["text"]


def test_source_policy_omits_blocked_leads_from_the_prompt_only(tmp_path):
    """Spec 9.4: a prohibited historical lead is omitted from prompt context, counted as a
    policy omission (not technical unsuitability), and never removed from the comparison."""
    from search_agent.history import render_same_brief_history

    cat, brief = _two_ready_campaigns(tmp_path)
    with cat:
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    blocked_identity = canonical_source_identity(CASE_URL)
    open_identity = canonical_source_identity(OTHER_CASE_URL)
    blocked_part = "github.com/org/repo"  # substring of CASE_URL only

    open_view = render_same_brief_history(history)
    policy_view = render_same_brief_history(history, blocked=[blocked_part])

    assert blocked_identity in open_view["text"]
    assert blocked_identity not in policy_view["text"]
    assert open_identity in policy_view["text"]
    assert policy_view["prompt_policy_omitted_count"] >= 1
    assert "omitted by source policy" in policy_view["text"]
    assert "technical suitability" in policy_view["text"]
    # Policy governs what is shown, not what is counted or compared.
    assert policy_view["comparison_campaign_count"] == open_view["comparison_campaign_count"]
    assert policy_view["comparison_snapshot_sha256"] == open_view["comparison_snapshot_sha256"]
    assert open_view["prompt_policy_omitted_count"] == 0
    assert "omitted by source policy" not in open_view["text"]
    assert {e["campaign_id"] for e in history["prior_campaigns"]} == {"c1", "c2"}


# ------------------------------------------------- V5.1 integration corrections (spec section 8)
# Read path, applicability and source restrictions. Every case runs through the recorded
# summaries and the real catalog; none calls a provider.


def _indexed_campaign(tmp_path, cat, campaign_id: str, pages: dict[str, str]) -> dict[str, str]:
    """A real attached run whose sources are indexed (searchable). Returns url -> source_id."""
    from search_agent.sources import SourceStore

    run_id = f"run-{campaign_id}"
    run_dir = tmp_path / "runs" / run_id
    store = SourceStore(run_dir / "sources")
    ids: dict[str, str] = {}
    for url, text in pages.items():
        record = store.add(text, kind="web_fetch", requested_url=url, final_url=url)
        ids[url] = record["source_id"]
    cat.register_run(run_id=run_id, out_dir=run_dir, outcome="findings_accepted")
    cat.attach_run(campaign_id, run_id)
    return ids


def _rich_seed(*, materials, evidence, status="ready"):
    seed = _seed(materials, evidence, status=status, rationale="accepted on the fixture case")
    seed["task_blueprint"] = {
        "difficulty_crux": "interacting monotonicity under the per-chunk schedule",
        "professional_goal": "a scorer that ranks schedules",
    }
    seed["private_answer_materials"] = [
        {"description": "PRIVATE-ANSWER-MARKER completed schedule"}
    ]
    return seed


def test_rich_retrieval_keeps_intended_use_and_blueprint_and_withholds_private_answers(tmp_path):
    brief = _brief()
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        material = _mat("case", "primary", evidence_indices=[0],
                        intended_use="INTENDED-USE-MARKER drives the CPU reduction order")
        output = _output("c1", brief, _rich_seed(
            materials=[material], evidence=[_ev("c1", "src_000001")]))
        record_campaign_summary(output, catalog=cat, output_path=tmp_path / "c1.json",
                                verified=True)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    from search_agent.history import render_same_brief_history

    text = render_same_brief_history(history)["text"]
    assert "INTENDED-USE-MARKER" in text
    assert "difficulty_crux: interacting monotonicity" in text
    assert "PRIVATE-ANSWER-MARKER" not in text


def test_investigation_observation_and_limitation_survive_together(tmp_path):
    from search_agent.history import render_same_brief_history

    brief = _brief()
    envelope = {
        "run_id": "run-c1", "status": "completed", "brief": "Probe CPU adaptation",
        "investigation_summary": {
            "examined": ["inspected the reduction"],
            "established": "OBSERVATION-MARKER the schedule tracks ownership",
            "limitations": "LIMITATION-MARKER measured only on CPU",
        },
    }
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        output = _output("c1", brief, _seed(
            [_mat("case", "primary", evidence_indices=[0])], [_ev("c1", "src_000001")]),
            envelopes=[envelope])
        record_campaign_summary(output, catalog=cat, output_path=tmp_path / "c1.json",
                                verified=True)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    lines = [line for line in render_same_brief_history(history)["text"].splitlines()
             if "OBSERVATION-MARKER" in line]
    assert len(lines) == 1
    assert "LIMITATION-MARKER" in lines[0]  # the consequential limitation stays with its finding


def test_nonready_candidate_is_a_lead_and_never_a_selection(tmp_path):
    from search_agent.history import build_cumulative_view, render_same_brief_history

    brief = _brief()
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        output = _output("c1", brief, _seed(
            [_mat("case", "primary", evidence_indices=[0])], [_ev("c1", "src_000001")],
            status="incomplete_budget"))
        record_campaign_summary(output, catalog=cat, output_path=tmp_path / "c1.json",
                                verified=False)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    text = render_same_brief_history(history)["text"]
    candidate = canonical_source_identity(CASE_URL)
    nonready = text.split("Nonready earlier campaigns", 1)[1]
    assert candidate in nonready  # shown as an unverified lead
    assert "Selected primary materials from verified ready campaigns" not in text
    assert build_cumulative_view(history["prior_campaigns"])["selected_identities"] == []


def test_same_identity_merges_while_distinct_identity_and_applicability_survive(tmp_path):
    from search_agent.history import build_cumulative_view

    brief = _brief()
    supported = {"direction": "Interleaved scheduling", "disposition": "investigated",
                 "applicability": "supported", "reason": "fits the mechanism"}
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL})
        _campaign(cat, "c2", {"src_000001": CASE_URL, "src_000002": OTHER_URL})
        record_campaign_summary(
            _output("c1", brief, _seed([], [], status="incomplete_budget"),
                    envelopes=[_envelope("run-c1", directions=[
                        {**supported, "source_ids": ["src_000001"]}])]),
            catalog=cat, output_path=tmp_path / "c1.json", verified=False)
        record_campaign_summary(
            _output("c2", brief, _seed([], [], status="incomplete_budget"),
                    envelopes=[_envelope("run-c2", directions=[
                        # same candidate identity, same outcome: equivalent, merges with c1
                        {**supported, "source_ids": ["src_000001"]},
                        # same candidate identity, different applicability: kept apart
                        {**supported, "applicability": "unknown", "source_ids": ["src_000001"]},
                        # different candidate identity: kept apart
                        {**supported, "source_ids": ["src_000002"]},
                    ])]),
            catalog=cat, output_path=tmp_path / "c2.json", verified=False)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    groups = build_cumulative_view(history["prior_campaigns"])["explored_directions"]
    assert len(groups) == 3
    merged = [g for g in groups if g["occurrences"] == 2]
    assert len(merged) == 1
    assert merged[0]["campaign_ids"] == ["c1", "c2"]
    assert merged[0]["applicability"] == "supported"
    assert sorted(g["applicability"] for g in groups) == ["supported", "supported", "unknown"]
    assert {tuple(g["source_identities"]) for g in groups} == {
        (canonical_source_identity(CASE_URL),), (canonical_source_identity(OTHER_URL),),
    }


def test_blocked_locator_hides_a_lead_whose_prose_has_no_url_and_keeps_the_comparison(tmp_path):
    from search_agent.history import render_same_brief_history

    brief = _brief()
    with _catalog(tmp_path) as cat:
        _campaign(cat, "c1", {"src_000001": CASE_URL, "src_000002": OTHER_URL})
        output = _output("c1", brief, _seed(
            [_mat("guide", "primary", evidence_indices=[0])], [_ev("c1", "src_000002")]),
            envelopes=[_envelope("run-c1", directions=[{
                "direction": "MECHANISM-LEAD-MARKER", "disposition": "investigated",
                "applicability": "supported", "reason": "the linked ticket covers it",
                "source_ids": ["src_000001"],
            }])])
        record_campaign_summary(output, catalog=cat, output_path=tmp_path / "c1.json",
                                verified=True)
        history = build_same_brief_history(cat, brief_sha256=brief, exclude_campaign_id="c9")
    open_view = render_same_brief_history(history)
    policy_view = render_same_brief_history(history, blocked=["org/repo/issues/42"])
    assert "MECHANISM-LEAD-MARKER" in open_view["text"]
    assert "MECHANISM-LEAD-MARKER" not in policy_view["text"]
    assert "the linked ticket" not in policy_view["text"]
    assert policy_view["prompt_policy_omitted_count"] >= 1
    for key in ("comparison_campaign_count", "comparison_ready_count",
                "comparison_snapshot_sha256"):
        assert policy_view[key] == open_view[key]


def test_catalog_search_records_and_inventory_respect_source_restrictions(tmp_path):
    from search_agent.host import (
        make_get_research_record_fn,
        make_list_research_records_fn,
        make_search_campaign_evidence_fn,
    )
    from search_agent.sources import SourceError

    campaigns_dir = tmp_path / "campaigns"
    blocked = ["github.com/org/repo"]
    with _catalog(tmp_path) as cat:
        ids = _indexed_campaign(tmp_path, cat, "cur", {
            CASE_URL: "restricted scheduling mechanism for the case",
            OTHER_URL: "permitted scheduling mechanism for the guide",
        })
        _indexed_campaign(tmp_path, cat, "other", {
            "https://example.net/other-campaign": "scheduling mechanism elsewhere",
        })
        open_hits, _ = cat.search_evidence("cur", "scheduling mechanism", top_k=5, mode="lexical")
        screened, _ = cat.search_evidence("cur", "scheduling mechanism", top_k=5, mode="lexical",
                                          blocked=blocked)
        inventory = cat.list_indexed_source_inventory("cur", blocked=blocked)
        with pytest.raises(SourceError):
            cat.get_research_record("cur", "run-cur", "source", ids[CASE_URL], blocked=blocked)
        permitted = cat.get_research_record("cur", "run-cur", "source", ids[OTHER_URL],
                                            blocked=blocked)

    assert {h["url"] for h in open_hits} == {CASE_URL, OTHER_URL}
    assert {h["url"] for h in screened} == {OTHER_URL}  # permitted current evidence still found
    assert all("example.net" not in h["url"] for h in screened)  # campaign isolation holds
    # The inventory lists titles; the restricted row is dropped and not counted.
    assert "restricted scheduling" not in inventory["text"]
    assert "permitted scheduling" in inventory["text"]
    assert inventory["total"] == 1
    assert [row["url"] for row in inventory["rows"]] == [OTHER_URL]
    assert permitted["source_id"] == ids[OTHER_URL]

    search = make_search_campaign_evidence_fn(campaign_id="cur", campaigns_dir=campaigns_dir,
                                              blocked=blocked)
    assert {h["url"] for h in search("scheduling mechanism", 5)} == {OTHER_URL}

    get_record = make_get_research_record_fn(campaign_id="cur", campaigns_dir=campaigns_dir,
                                             blocked=blocked)
    refused = get_record("run-cur", "source", ids[CASE_URL])
    assert refused["ok"] is False
    refusal = json.dumps(refused)  # a refusal names neither the blocked locator nor its content
    assert "github.com" not in refusal and "restricted scheduling" not in refusal
    assert get_record("run-cur", "source", ids[OTHER_URL])["ok"] is True

    listed = make_list_research_records_fn(campaign_id="cur", campaigns_dir=campaigns_dir,
                                           blocked=blocked)(record_type="source")
    assert listed["ok"] is True
    assert ids[CASE_URL] not in {r["record_id"] for r in listed["records"]}
    assert ids[OTHER_URL] in {r["record_id"] for r in listed["records"]}


def test_researcher_search_evidence_withholds_blocked_hits(tmp_path):
    from search_agent import ResearchError, research
    from tests.test_agent import ScriptedModel

    campaigns_dir = tmp_path / "campaigns"
    with _catalog(tmp_path) as cat:
        _indexed_campaign(tmp_path, cat, "cur", {
            CASE_URL: "restricted scheduling mechanism for the case",
            OTHER_URL: "permitted scheduling mechanism for the guide",
        })
    seen: list[list[dict]] = []

    def capture(messages):
        seen.append(list(messages))
        return ("search", {"query": "again", "source": "web"})

    steps = [("search_evidence", {"query": "scheduling mechanism", "top_k": 5}), capture]
    with pytest.raises(ResearchError):
        research(
            "Establish the scheduling mechanism.",
            out_dir=tmp_path / "run", model="fake", client=ScriptedModel(steps),
            campaign_id="cur", campaigns_dir=campaigns_dir,
            blocked=["github.com/org/repo"], max_turns=2,
            search=lambda query, source: [],
            fetch=lambda url, blocked: (url, "unused"),
        )
    tool_payloads = [json.loads(m["content"]) for m in seen[0] if m["role"] == "tool"]
    results = [hit for payload in tool_payloads for hit in payload.get("results", [])]
    urls = {hit.get("url") for hit in results}
    assert OTHER_URL in urls
    assert CASE_URL not in urls
    assert "restricted scheduling" not in json.dumps(tool_payloads)


def test_redirect_into_a_blocked_locator_is_refused_and_not_stored(tmp_path):
    from search_agent import ResearchError, research
    from tests.test_agent import ScriptedModel

    seen: list[list[dict]] = []

    def capture(messages):
        seen.append(list(messages))
        return ("search", {"query": "again", "source": "web"})

    start = "https://docs.example.org/guide"
    restricted_final = "https://github.com/org/repo/issues/42"
    with pytest.raises(ResearchError):
        research(
            "Establish the guide content.",
            out_dir=tmp_path / "run", model="fake",
            client=ScriptedModel([("web_fetch", {"url": start}), capture]),
            blocked=["github.com/org/repo"], max_turns=2,
            search=lambda query, source: [],
            fetch=lambda url, blocked: (restricted_final, "RESTRICTED-BODY-MARKER text"),
        )
    transcript = json.dumps([m for m in seen[0] if m["role"] == "tool"])
    assert "blocked for this run" in transcript
    assert "RESTRICTED-BODY-MARKER" not in transcript
    stored = (tmp_path / "run" / "sources" / "index.jsonl")
    assert not stored.exists() or "github.com/org/repo" not in stored.read_text()


def test_findings_schema_accepts_optional_applicability_and_rejects_invalid_values():
    import jsonschema

    from search_agent import load_findings_schema

    schema = load_findings_schema()

    def payload(direction: dict) -> dict:
        return {
            "findings": [], "local_probes": [],
            "investigation_summary": {
                "examined": [], "established": "", "limitations": "",
                "directions": [direction],
            },
        }

    base = {"direction": "d", "disposition": "investigated", "reason": "r"}
    jsonschema.validate(payload(base), schema)  # absent applicability is valid
    for value in ("supported", "incompatible", "unknown"):
        jsonschema.validate(payload({**base, "applicability": value}), schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(payload({**base, "applicability": "distinct"}), schema)


def test_applicability_is_preserved_through_normalization_and_handoff_and_absent_stays_unknown(
    tmp_path,
):
    from search_agent.directions import normalize_directions
    from search_agent.outcome import build_run_outcome

    raw = [
        {"direction": "a", "disposition": "investigated", "applicability": "supported",
         "reason": "observed fit"},
        {"direction": "b", "disposition": "investigated", "applicability": "maybe"},
        {"direction": "c", "disposition": "rejected", "reason": "policy denial"},
    ]
    normalized = normalize_directions(raw)
    assert [d.get("applicability") for d in normalized] == ["supported", None, None]
    assert "reason" not in normalized[1]  # no reason is invented for an unrecognized entry

    envelope = build_run_outcome(
        brief="b", run_id="run-x", out_dir=tmp_path,
        result={"findings": [], "local_probes": [],
                "investigation_summary": {"examined": [], "established": "",
                                          "limitations": "", "directions": raw}},
    )
    handed = envelope["investigation_summary"]["directions"]
    assert handed[0]["applicability"] == "supported"
    assert "applicability" not in handed[1] and "applicability" not in handed[2]
