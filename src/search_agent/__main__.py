"""Command line: `search-agent run "<task>" --out DIR --model M` and `search-agent verify DIR`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

from dotenv import load_dotenv

from .agent import research, verify
from .finish import verify_campaign_output
from .sandbox import DEFAULT_IMAGE, Sandbox


def main() -> None:
    # Load search-agent/.env, then the current directory. Existing env wins.
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    load_dotenv()
    parser = argparse.ArgumentParser(prog="search-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="research one task")
    run.add_argument("task")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--model", default=os.environ.get("SEARCH_AGENT_MODEL"))
    run.add_argument(
        "--purpose",
        choices=["task_seed", "evidence_collection"],
        help=(
            "task_seed: seed mission + schemas/seed.json; "
            "evidence_collection: V3 findings-only worker (no campaign seed)"
        ),
    )
    run.add_argument("--answer-schema", type=Path, help="JSON Schema file for the answer")
    run.add_argument("--block", action="append", default=[], help="URL substring to exclude")
    run.add_argument("--max-searches", type=int, default=10)
    run.add_argument("--max-reads", type=int, default=15)
    run.add_argument("--sandbox", action="store_true", help="give the model a Docker sandbox")
    run.add_argument("--sandbox-image", default=DEFAULT_IMAGE)
    run.add_argument(
        "--campaign",
        default=None,
        help="campaign id for historical search_evidence (host-selected)",
    )
    run.add_argument(
        "--campaigns-dir",
        type=Path,
        default=Path(os.environ["SEARCH_AGENT_CAMPAIGNS_DIR"])
        if os.environ.get("SEARCH_AGENT_CAMPAIGNS_DIR")
        else None,
        help="directory for campaign catalog SQLite (default: ./campaigns)",
    )
    run.add_argument(
        "--evidence-retrieval",
        choices=["lexical", "semantic", "hybrid"],
        default=None,
        help="campaign search_evidence mode (default: env SEARCH_AGENT_EVIDENCE_RETRIEVAL or hybrid)",
    )
    run.add_argument(
        "--contract-version",
        choices=["v4", "v5a", "v5"],
        default="v4",
        help="researcher contract version (default: v4)",
    )
    check = commands.add_parser(
        "verify", help="re-check a saved run directory or campaign output JSON"
    )
    check.add_argument("out", type=Path)
    check.add_argument(
        "--campaigns-dir",
        type=Path,
        default=None,
        help="campaign catalog directory when verifying a supervisor campaign output JSON",
    )
    args = parser.parse_args()

    if args.command == "verify":
        if args.out.is_file():
            if args.campaigns_dir is None:
                parser.error("--campaigns-dir is required when verifying a campaign output JSON")
            errors = verify_campaign_output(args.out, args.campaigns_dir)
        else:
            errors = verify(args.out)
        print("\n".join(errors) or "ok")
        sys.exit(1 if errors else 0)
    if not args.model:
        parser.error("--model or SEARCH_AGENT_MODEL is required")
    schema = json.loads(args.answer_schema.read_text()) if args.answer_schema else None
    with ExitStack() as stack:
        sandbox = (
            stack.enter_context(Sandbox(args.out / "workspace", args.sandbox_image))
            if args.sandbox
            else None
        )
        result = research(
            args.task,
            out_dir=args.out,
            model=args.model,
            purpose=args.purpose,
            answer_schema=schema,
            blocked=args.block,
            max_searches=args.max_searches,
            max_reads=args.max_reads,
            sandbox=sandbox,
            campaign_id=args.campaign,
            campaigns_dir=args.campaigns_dir,
            evidence_retrieval=args.evidence_retrieval,
            contract_version=args.contract_version,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
