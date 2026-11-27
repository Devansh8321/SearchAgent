"""Live V5 supervisor smoke script (supports V4 vs V5A vs V5 comparison on any charter)."""

from __future__ import annotations

import argparse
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

from search_agent.finish import verify_campaign_output  # noqa: E402
from search_agent.host import (  # noqa: E402
    make_conduct_research,
    make_get_research_record_fn,
    make_list_research_records_fn,
    make_search_campaign_evidence_fn,
)
from search_agent.supervisor import run_supervisor  # noqa: E402

DEFAULT_CHARTER = ROOT / "eval" / "briefs" / "v4-vpp-divergence.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a live V5 (or V4/V5A) supervisor smoke.")
    parser.add_argument("--charter", type=Path, default=DEFAULT_CHARTER)
    parser.add_argument("--campaign-id", default=None)
    parser.add_argument("--contract-version", choices=["v4", "v5a", "v5"], default="v5")
    parser.add_argument("--model", default=os.environ.get("SEARCH_AGENT_MODEL") or "glm-5.3")
    parser.add_argument("--max-runs", type=int, default=3)
    parser.add_argument(
        "--max-turns",
        type=int,
        default=24,
        help=("Full V5: ordinary investigation/drafting turns. V4/V5A: supervisor turn budget."),
    )
    parser.add_argument(
        "--review-tail-turns",
        type=int,
        default=8,
        help=(
            "Full V5 only: protected tail turns for draft, quality review, finalize and "
            "bounded revision. Research never starts in the tail. Total = max-turns + tail."
        ),
    )
    parser.add_argument("--research-turns", type=int, default=30)
    parser.add_argument(
        "--use-secondary",
        action="store_true",
        help="Use SECONDARY_API_KEY and SECONDARY_BASE_URL from environment/.env",
    )
    args = parser.parse_args()

    charter_path = args.charter.resolve()
    charter = json.loads(charter_path.read_text(encoding="utf-8"))
    campaign_id = args.campaign_id or f"{args.contract_version}-{charter_path.stem}-smoke-1"

    base = ROOT / "runs" / f"smoke-{args.contract_version}"
    campaigns_dir = base / "campaigns"
    runs_dir = base / "runs"
    out_dir = base / "results"
    for d in (out_dir, campaigns_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.use_secondary:
        api_key = os.environ.get("SECONDARY_API_KEY")
        base_url = os.environ.get("SECONDARY_BASE_URL")
        if not api_key:
            raise SystemExit("SECONDARY_API_KEY is not set in environment or .env")
        client = OpenAI(api_key=api_key, base_url=base_url or None)
        print(f"endpoint=secondary ({base_url or 'default'})")
    else:
        client = OpenAI()
        print(f"endpoint=primary ({os.environ.get('OPENAI_BASE_URL') or 'default'})")
    print(f"model={args.model}")
    print(f"contract_version={args.contract_version}")
    print(f"charter={charter_path.name}")
    print(f"campaign_id={campaign_id}")
    print(f"out={base}")

    conduct = make_conduct_research(
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        runs_dir=runs_dir,
        model=args.model,
        client=client,
        planner_charter=charter,
        use_sandbox=True,
        contract_version=args.contract_version,
        research_kwargs={
            "max_turns": args.research_turns,
            "max_searches": 10,
            "max_reads": 15,
            "evidence_retrieval": "lexical",
            "auto_embedder": False,
        },
    )
    search_fn = make_search_campaign_evidence_fn(
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        mode="lexical",
    )
    get_record_fn = make_get_research_record_fn(
        campaign_id=campaign_id, campaigns_dir=campaigns_dir
    )
    list_records_fn = make_list_research_records_fn(
        campaign_id=campaign_id, campaigns_dir=campaigns_dir
    )
    result = run_supervisor(
        charter=charter,
        campaign_id=campaign_id,
        model=args.model,
        client=client,
        conduct_research=conduct,
        max_research_runs=args.max_runs,
        max_supervisor_turns=args.max_turns,
        checkpoint_path=out_dir / f"{campaign_id}.checkpoint.json",
        search_evidence_fn=search_fn,
        get_record_fn=get_record_fn,
        list_records_fn=list_records_fn,
        force_finish_on_budget=True,
        campaigns_dir=campaigns_dir,
        contract_version=args.contract_version,
        return_unvalidated_on_exhaustion=True,
        review_tail_turns=args.review_tail_turns,
    )
    path = out_dir / f"{campaign_id}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    finished = result.get("result") or {}
    gate = result.get("quality_gate") or {}
    if gate:
        reviews = gate.get("reviews") or []
        print(
            f"budget ordinary={gate.get('ordinary_turns')} tail={gate.get('tail_turns')} "
            f"total={gate.get('total_turns')} turns_used={result.get('usage', {}).get('turns')} "
            f"phase={gate.get('phase')} revisions={gate.get('revision')} "
            f"reviews={[(r.get('revision'), r.get('decision')) for r in reviews]} "
            f"research_attempts={result.get('progress', {}).get('attempts_used')}"
        )
    if result.get("validated") is False:
        failed_checks = result.get("failed_checks") or finished.get("failed_checks") or []
        print(
            f"WARNING: final finish_campaign submission failed host validation; "
            f"output contract may be incomplete -> {path}",
            file=sys.stderr,
        )
        print(
            f"status={finished.get('status')} "
            f"validated=False "
            f"contract={finished.get('contract_version', '4.0')} "
            f"attempts={finished.get('attempts_used')} "
            f"turns={result.get('usage', {}).get('turns')} "
            f"failed_checks={len(failed_checks)} "
            f"-> {path}"
        )
        for err in failed_checks:
            print(f"  FAILED CHECK: {err}", file=sys.stderr)
        sys.exit(1)
    verify_errors = verify_campaign_output(path, campaigns_dir)
    print(
        f"status={finished.get('status')} "
        f"validated=True "
        f"contract={finished.get('contract_version', '4.0')} "
        f"attempts={finished.get('attempts_used')} "
        f"turns={result.get('usage', {}).get('turns')} "
        f"offline_verify={'ok' if not verify_errors else f'FAILED ({len(verify_errors)})'} "
        f"-> {path}"
    )
    if verify_errors:
        for err in verify_errors:
            print(f"  VERIFY ERROR: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
