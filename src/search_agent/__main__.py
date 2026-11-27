"""Command line for the V5.1 Search Agent.

    search-agent campaign --planner-brief BRIEF.json --campaign-id ID --out DIR --model M
    search-agent verify PATH [--campaigns-dir DIR]

``campaign`` runs one supervised V5.1 campaign from the exact upstream planner brief. The
brief is validated before any provider call. ``verify`` re-checks a saved campaign output
JSON against its trusted campaign catalog, or re-checks a single run directory.

The generic one-shot research helper is library-only (``search_agent.research``); it is not
a command because it cannot take the frozen planner brief.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import verify
from .campaign import CampaignCatalog
from .finish import verify_campaign_output
from .history import build_same_brief_history, record_campaign_summary
from .host import (
    make_conduct_research,
    make_get_research_record_fn,
    make_list_research_records_fn,
    make_search_campaign_evidence_fn,
)
from .planner import PlannerBriefError, canonical_brief_sha256, parse_planner_brief_text
from .run_meta import CAMPAIGN_BUDGET_DEFAULTS, CANONICAL_CONTRACT_VERSION, campaign_run_config
from .sandbox import DEFAULT_IMAGE, target_image_problems
from .sources import normalize_blocked
from .supervisor import run_supervisor


def _campaign(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.model:
        parser.error("--model or SEARCH_AGENT_MODEL is required")
    if any(not str(item).strip() for item in args.block):
        # A blank pattern is a substring of every URL; refuse rather than block everything.
        parser.error("--block requires a nonblank substring")
    blocked = normalize_blocked(args.block)
    try:
        brief = parse_planner_brief_text(args.planner_brief.read_text(encoding="utf-8"))
    except PlannerBriefError as exc:
        print("planner brief rejected before any provider call:", file=sys.stderr)
        for err in exc.errors:
            print(f"  {err}", file=sys.stderr)
        return 2
    if args.require_target_image:
        problems = target_image_problems(
            sandbox_enabled=bool(args.sandbox),
            sandbox_image=args.sandbox_image,
            target_image=str(brief["environment_contract"]["base_image"]),
        )
        if problems:
            print("target image requirement failed before any provider call:", file=sys.stderr)
            for problem in problems:
                print(f"  {problem}", file=sys.stderr)
            return 2
    from openai import OpenAI

    out = Path(args.out)
    campaigns_dir = args.campaigns_dir or out / "campaigns"
    runs_dir = out / "runs"
    # Opt-out withholds earlier campaigns from the model only. The host still loads and compares
    # same-brief summaries, and this campaign's own summary is still recorded below.
    history_enabled = not args.no_campaign_history
    out.mkdir(parents=True, exist_ok=True)
    campaigns_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAI()  # reads OPENAI_API_KEY and OPENAI_BASE_URL
    campaign_id = args.campaign_id
    # Same-brief history comes only from the trusted catalog (--campaigns-dir). An empty or
    # per-campaign catalog yields no history, so a first campaign runs without it.
    with CampaignCatalog(campaigns_dir) as catalog:
        same_brief_history = build_same_brief_history(
            catalog,
            brief_sha256=canonical_brief_sha256(brief),
            exclude_campaign_id=campaign_id,
        )
    conduct = make_conduct_research(
        campaign_id=campaign_id,
        campaigns_dir=campaigns_dir,
        runs_dir=runs_dir,
        model=args.model,
        client=client,
        planner_brief=brief,
        use_sandbox=args.sandbox,
        sandbox_image=args.sandbox_image,
        research_kwargs={
            "max_turns": args.research_turns,
            "max_searches": args.max_searches,
            "max_reads": args.max_reads,
            "evidence_retrieval": args.evidence_retrieval,
            "blocked": list(blocked),
        },
    )
    result = run_supervisor(
        planner_brief=brief,
        campaign_id=campaign_id,
        model=args.model,
        client=client,
        conduct_research=conduct,
        max_research_runs=args.max_runs,
        max_supervisor_turns=args.max_turns,
        checkpoint_path=out / f"{campaign_id}.checkpoint.json",
        search_evidence_fn=make_search_campaign_evidence_fn(
            campaign_id=campaign_id, campaigns_dir=campaigns_dir, mode=args.evidence_retrieval,
            blocked=blocked,
        ),
        get_record_fn=make_get_research_record_fn(
            campaign_id=campaign_id, campaigns_dir=campaigns_dir, blocked=blocked
        ),
        list_records_fn=make_list_research_records_fn(
            campaign_id=campaign_id, campaigns_dir=campaigns_dir, blocked=blocked
        ),
        blocked=blocked,
        campaigns_dir=campaigns_dir,
        review_tail_turns=args.review_tail_turns,
        return_unvalidated_on_exhaustion=True,
        same_brief_history=same_brief_history,
        campaign_history_enabled=history_enabled,
        run_config=campaign_run_config(
            campaign_history_enabled=history_enabled,
            evidence_retrieval=args.evidence_retrieval,
            sandbox_enabled=bool(args.sandbox),
            sandbox_image=args.sandbox_image,
            require_target_image=bool(args.require_target_image),
            research_turns=args.research_turns,
            max_searches=args.max_searches,
            max_reads=args.max_reads,
            blocked_patterns=list(blocked),
        ),
    )
    path = out / f"{campaign_id}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    validated = result.get("validated") is True
    errors: list[str] = []
    if validated:
        errors = verify_campaign_output(path, campaigns_dir)
        for err in errors:
            print(f"VERIFY ERROR: {err}", file=sys.stderr)
    else:
        for err in result.get("failed_checks") or []:
            print(f"FAILED CHECK: {err}", file=sys.stderr)
    # Every campaign with an output leaves a same-brief summary; only verified ready ones
    # establish prior primary selections (the status is recorded either way).
    with CampaignCatalog(campaigns_dir) as catalog:
        summary = record_campaign_summary(
            result,
            catalog=catalog,
            output_path=path,
            verified=validated and not errors,
            supplied_history=same_brief_history,
        )
    history_status = summary["outcome_status"] if summary else "not_recorded"
    diversity = summary["diversity"]["label"] if summary else "not_evaluated"
    if not validated:
        print(f"not validated -> {path} same_brief_history_status={history_status} "
              f"diversity={diversity}", file=sys.stderr)
        return 1
    print(f"validated=True contract={CANONICAL_CONTRACT_VERSION} offline_verify="
          f"{'ok' if not errors else 'FAILED'} same_brief_history_status={history_status} "
          f"diversity={diversity} -> {path}")
    return 1 if errors else 0


def main() -> None:
    # Load search-agent/.env, then the current directory. Existing env wins.
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    load_dotenv()
    parser = argparse.ArgumentParser(prog="search-agent")
    commands = parser.add_subparsers(dest="command", required=True)

    camp = commands.add_parser("campaign", help="run one supervised V5.1 campaign")
    camp.add_argument("--planner-brief", type=Path, required=True,
                      help="exact upstream planner brief JSON (validated before any call)")
    camp.add_argument("--campaign-id", required=True)
    camp.add_argument("--out", type=Path, required=True,
                      help="output directory: checkpoint, runs/, campaign JSON")
    camp.add_argument("--model", default=os.environ.get("SEARCH_AGENT_MODEL"))
    camp.add_argument("--campaigns-dir", type=Path, default=None,
                      help="trusted catalog directory (default: OUT/campaigns). Share one "
                           "directory across repeated campaigns of the same brief to enable "
                           "same-brief history")
    defaults = CAMPAIGN_BUDGET_DEFAULTS
    camp.add_argument("--max-runs", type=int, default=defaults["max_research_runs"],
                      help=f"research runs (default {defaults['max_research_runs']})")
    camp.add_argument("--max-turns", type=int, default=defaults["max_supervisor_turns"],
                      help="ordinary supervisor turns (investigation and drafting)")
    camp.add_argument("--review-tail-turns", type=int, default=defaults["review_tail_turns"],
                      help="protected tail for draft, quality review and finalization")
    camp.add_argument("--research-turns", type=int, default=defaults["research_turns"],
                      help="turns per research run")
    camp.add_argument("--max-searches", type=int, default=defaults["max_searches"])
    camp.add_argument("--max-reads", type=int, default=defaults["max_reads"])
    camp.add_argument("--evidence-retrieval", choices=["lexical", "semantic", "hybrid"],
                      default="lexical")
    camp.add_argument("--block", action="append", default=[], metavar="SUBSTRING",
                      help="source restriction: a case-insensitive URL substring that search "
                           "results, fetches, cached evidence and history must not expose. "
                           "Repeatable; best-effort within supported application paths only")
    camp.add_argument("--no-campaign-history", action="store_true",
                      help="do not show earlier same-brief campaigns to the model (host "
                           "comparison and this campaign's own summary are still recorded)")
    camp.add_argument("--sandbox", action="store_true",
                      help="give each research run a Docker sandbox")
    camp.add_argument("--sandbox-image", default=DEFAULT_IMAGE,
                      help="host-selected research image (trusted; the model cannot set it)")
    camp.add_argument("--require-target-image", action="store_true",
                      help="fail before any provider call unless --sandbox-image is the brief's "
                           "environment_contract.base_image and that image is present locally")

    check = commands.add_parser(
        "verify", help="re-check a saved run directory or campaign output JSON"
    )
    check.add_argument("path", type=Path)
    check.add_argument("--campaigns-dir", type=Path, default=None,
                       help="trusted catalog directory (required for campaign output JSON)")
    args = parser.parse_args()

    if args.command == "verify":
        if args.path.is_file():
            if args.campaigns_dir is None:
                parser.error("--campaigns-dir is required when verifying a campaign output JSON")
            errors = verify_campaign_output(args.path, args.campaigns_dir)
        else:
            errors = verify(args.path)
        print("\n".join(errors) or "ok")
        sys.exit(1 if errors else 0)
    sys.exit(_campaign(args, parser))


if __name__ == "__main__":
    main()
