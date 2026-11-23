"""Live V3-C supervisor smoke against eval/campaigns/v3_smoke charters."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

load_dotenv(ROOT / ".env")
load_dotenv()

from search_agent.host import (  # noqa: E402
    make_conduct_research,
    make_search_campaign_evidence_fn,
)
from search_agent.supervisor import run_supervisor  # noqa: E402

OBJECTIVES = ROOT / "eval" / "campaigns" / "v3_smoke"

# Which charters to run this smoke (paths relative to OBJECTIVES).
CAMPAIGNS = [
    {
        "campaign_id": "v3c-db-storage-5-sandbox-r4",
        "objective_file": "01-db-storage.md",
        "use_sandbox": True,
    },
]


def main() -> None:
    model = os.environ.get("SEARCH_AGENT_MODEL") or "gpt-4.1-mini"
    base = ROOT / "runs" / "smoke-v3c"
    campaigns_dir = base / "campaigns"
    runs_dir = base / "runs"
    out_dir = base / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    campaigns_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI()
    print(f"model={model}")
    print(f"out={base}")
    print(f"objectives={OBJECTIVES}")

    for spec in CAMPAIGNS:
        cid = spec["campaign_id"]
        objective = (OBJECTIVES / spec["objective_file"]).read_text().strip()
        print(f"\n=== {cid} ===")
        print(f"from {spec['objective_file']}")
        print(objective[:120] + "...")
        conduct = make_conduct_research(
            campaign_id=cid,
            campaigns_dir=campaigns_dir,
            runs_dir=runs_dir,
            model=model,
            client=client,
            use_sandbox=bool(spec.get("use_sandbox")),
            research_kwargs={
                "max_turns": 30,
                "max_searches": 10,
                "max_reads": 15,
                "evidence_retrieval": "lexical",
                "auto_embedder": False,
            },
        )
        search_fn = make_search_campaign_evidence_fn(
            campaign_id=cid,
            campaigns_dir=campaigns_dir,
            mode="lexical",
        )
        result = run_supervisor(
            objective,
            campaign_id=cid,
            model=model,
            client=client,
            conduct_research=conduct,
            max_research_runs=3,
            max_supervisor_turns=15,
            checkpoint_path=out_dir / f"{cid}.checkpoint.json",
            search_evidence_fn=search_fn,
            force_finish_on_budget=True,
        )
        path = out_dir / f"{cid}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        finished = result.get("result") or {}
        print(
            f"status={finished.get('status')} "
            f"attempts={finished.get('attempts_used')} "
            f"turns={result.get('usage', {}).get('turns')} "
            f"-> {path}"
        )


if __name__ == "__main__":
    main()
