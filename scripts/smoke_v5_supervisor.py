"""Live V5.1 supervisor smoke: one campaign from an exact upstream planner brief.

This is a thin wrapper over the ``search-agent campaign`` command. It exists for manual
live runs and makes provider calls. It is not part of the offline test suite and does not
run a campaign unless invoked explicitly.

Each campaign gets its own output directory (``<--out>/<campaign-id>``). All campaigns started
by this wrapper share one trusted catalog, ``<--out>/campaigns`` by default, so later campaigns
for the same planner brief can see earlier verified selections. Pass ``--campaigns-dir`` to use
a different shared catalog. Exact brief hashes keep unrelated task families apart.

Example (the default brief is the HQ VPP-training input):

    .venv/bin/python scripts/smoke_v5_supervisor.py --campaign-id vpp-smoke-1 --sandbox
    .venv/bin/python scripts/smoke_v5_supervisor.py --campaign-id vpp-smoke-2 --sandbox \
        --campaigns-dir runs/smoke-v5.1/campaigns
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from search_agent.run_meta import CAMPAIGN_BUDGET_DEFAULTS  # noqa: E402

DEFAULT_BRIEF = ROOT / "eval" / "hq" / "vpp-training" / "input" / "planner-brief.json"


def build_command(args: argparse.Namespace, *, python: str = sys.executable) -> list[str]:
    """The exact ``search_agent campaign`` invocation for these arguments.

    The shared catalog defaults to ``<--out>/campaigns`` so repeated smoke campaigns persist
    history across separate process invocations.
    """
    campaigns_dir = args.campaigns_dir or (args.out / "campaigns")
    cmd = [
        python, "-m", "search_agent", "campaign",
        "--planner-brief", str(args.planner_brief.resolve()),
        "--campaign-id", args.campaign_id,
        "--out", str((args.out / args.campaign_id).resolve()),
        "--campaigns-dir", str(campaigns_dir.resolve()),
        "--model", args.model,
        "--max-runs", str(args.max_runs),
        "--max-turns", str(args.max_turns),
        "--review-tail-turns", str(args.review_tail_turns),
    ]
    for pattern in getattr(args, "block", None) or []:
        cmd += ["--block", pattern]
    if getattr(args, "no_campaign_history", False):
        cmd.append("--no-campaign-history")
    if args.sandbox:
        cmd.append("--sandbox")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one live V5.1 campaign smoke.")
    parser.add_argument("--planner-brief", type=Path, default=DEFAULT_BRIEF)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--model", default=os.environ.get("SEARCH_AGENT_MODEL"))
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "smoke-v5.1")
    parser.add_argument(
        "--campaigns-dir", type=Path, default=None,
        help="shared trusted catalog (default: <--out>/campaigns, shared by all campaigns)",
    )
    parser.add_argument(
        "--max-runs", type=int, default=CAMPAIGN_BUDGET_DEFAULTS["max_research_runs"]
    )
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--review-tail-turns", type=int, default=8)
    parser.add_argument("--sandbox", action="store_true")
    parser.add_argument(
        "--block", action="append", default=[], metavar="SUBSTRING",
        help="source restriction forwarded to search-agent campaign (repeatable)",
    )
    parser.add_argument(
        "--no-campaign-history", action="store_true",
        help="withhold earlier same-brief campaigns from the model (host comparison and "
             "this campaign's own summary are still recorded)",
    )
    args = parser.parse_args()
    if not args.model:
        parser.error("--model or SEARCH_AGENT_MODEL is required")
    if any(not item.strip() for item in args.block):
        parser.error("--block requires a nonblank substring")

    cmd = build_command(args)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    print(f"planner_brief={args.planner_brief.name} campaign_id={args.campaign_id} "
          f"campaigns_dir={cmd[cmd.index('--campaigns-dir') + 1]}")
    raise SystemExit(subprocess.call(cmd, env=env, cwd=ROOT))


if __name__ == "__main__":
    main()
