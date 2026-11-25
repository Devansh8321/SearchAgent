"""V4-B: source titles and campaign inventory."""

from __future__ import annotations

import json
from pathlib import Path

from search_agent.campaign import CampaignCatalog
from search_agent.host import format_campaign_context
from search_agent.sources import SourceStore, derive_source_title


def test_derive_source_title_from_html_title():
    text = "<html><head><title>WAL File Format</title></head><body>body</body></html>"
    assert derive_source_title(text, url="https://example.org/wal") == "WAL File Format"


def test_source_store_writes_title_to_index(tmp_path: Path):
    store = SourceStore(tmp_path / "sources")
    record = store.add(
        "# Checkpoint recovery\n\nDetails about recovery.",
        kind="web_fetch",
        requested_url="https://example.org/recovery",
        final_url="https://example.org/recovery",
    )
    assert record["title"]
    assert "Checkpoint" in record["title"] or "recovery" in record["title"].lower()
    line = (tmp_path / "sources" / "index.jsonl").read_text().strip()
    saved = json.loads(line)
    assert saved["title"] == record["title"]


def test_campaign_inventory_groups_titles(tmp_path: Path):
    campaigns = tmp_path / "campaigns"
    runs = tmp_path / "runs"
    run_id = "run-title-1"
    out_dir = runs / run_id
    store = SourceStore(out_dir / "sources")
    store.add(
        "<title>Recovery Notes</title>\nbody about checkpoints",
        kind="web_fetch",
        requested_url="https://example.org/recovery.pdf",
        final_url="https://example.org/recovery.pdf",
    )
    store.add(
        "plain text without a title tag but long enough to use",
        kind="web_fetch",
        requested_url="https://example.org/other",
        final_url="https://example.org/other",
    )
    (out_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "out_dir": str(out_dir),
                "purpose": "evidence_collection",
                "outcome": "findings_accepted",
            }
        )
    )
    catalog = CampaignCatalog(campaigns)
    catalog.create_campaign("inv-camp")
    catalog.sync_run_from_out_dir(out_dir)
    catalog.attach_run("inv-camp", run_id)
    inv = catalog.list_indexed_source_inventory("inv-camp", max_rows=10)
    assert inv["total"] >= 1
    assert "Recovery" in inv["text"] or "recovery" in inv["text"].lower()
    assert "Searchable historical library" in inv["text"]
    catalog.close()


def test_format_campaign_context_includes_prior_summary_and_inventory():
    text = format_campaign_context(
        attempts_used=1,
        attempts_max=3,
        prior_envelopes=[
            {
                "run_id": "run-a",
                "status": "completed",
                "brief": "Investigate WAL recovery semantics in depth for durability.",
                "investigation_summary": {
                    "examined": ["fileformat docs"],
                    "established": "Header checksum rules documented.",
                    "limitations": "",
                },
            }
        ],
        source_inventory_text=(
            "Searchable historical library (use search_evidence; not citable as-is):\n"
            "  run-a:\n"
            "    - Recovery.pdf\n"
            "  Showing 1 of 1 indexed source occurrences."
        ),
    )
    assert "Research attempt 2/3" in text
    assert "run-a" in text
    assert "Header checksum" in text
    assert "Recovery.pdf" in text
    assert "not citable evidence" in text
