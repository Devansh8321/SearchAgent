"""Live V4 supervisor smoke with condensed Issue #1 planner brief."""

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

CHARTER_PATH = ROOT / "eval" / "briefs" / "v4-vpp-divergence.json"
CAMPAIGN_ID = "v4-vpp-divergence-smoke-1"


def main() -> None:
    model = os.environ.get("SEARCH_AGENT_MODEL") or "glm-5.3"
    base = ROOT / "runs" / "smoke-v4"
    campaigns_dir = base / "campaigns"
    runs_dir = base / "runs"
    out_dir = base / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    campaigns_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    charter = json.loads(CHARTER_PATH.read_text())
    client = OpenAI()
    print(f"model={model}")
    print(f"out={base}")
    print(f"charter={CHARTER_PATH.name}")
    print(f"campaign_id={CAMPAIGN_ID}")

    conduct = make_conduct_research(
        campaign_id=CAMPAIGN_ID,
        campaigns_dir=campaigns_dir,
        runs_dir=runs_dir,
        model=model,
        client=client,
        planner_charter=charter,
        use_sandbox=True,
        research_kwargs={
            "max_turns": 30,
            "max_searches": 10,
            "max_reads": 15,
            "evidence_retrieval": "lexical",
            "auto_embedder": False,
        },
    )
    search_fn = make_search_campaign_evidence_fn(
        campaign_id=CAMPAIGN_ID,
        campaigns_dir=campaigns_dir,
        mode="lexical",
    )
    result = run_supervisor(
        charter=charter,
        campaign_id=CAMPAIGN_ID,
        model=model,
        client=client,
        conduct_research=conduct,
        max_research_runs=3,
        max_supervisor_turns=15,
        checkpoint_path=out_dir / f"{CAMPAIGN_ID}.checkpoint.json",
        search_evidence_fn=search_fn,
        force_finish_on_budget=True,
        campaigns_dir=campaigns_dir,
    )
    path = out_dir / f"{CAMPAIGN_ID}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    finished = result.get("result") or {}
    print(
        f"status={finished.get('status')} "
        f"attempts={finished.get('attempts_used')} "
        f"mode={finished.get('mode')} "
        f"turns={result.get('usage', {}).get('turns')} "
        f"-> {path}"
    )


if __name__ == "__main__":
    main()
