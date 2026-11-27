"""Research agent whose cited claims are bound to stored sources and verbatim quotes."""

from .agent import ResearchError, load_findings_schema, research, verify
from .campaign import CampaignCatalog
from .finish import load_finish_v5_schema, verify_campaign_output
from .host import (
    make_conduct_research,
    make_get_research_record_fn,
    make_list_research_records_fn,
    make_search_campaign_evidence_fn,
)
from .outcome import build_run_outcome
from .planner import (
    PlannerBriefError,
    build_requirement_inventory,
    canonical_brief_sha256,
    load_planner_brief_schema,
    parse_planner_brief_text,
    validate_planner_brief,
)
from .probes import ExecutionError, ExecutionStore, validate_local_probes, verify_run_probes
from .sandbox import Sandbox
from .supervisor import run_supervisor

__all__ = [
    "CampaignCatalog",
    "ExecutionError",
    "ExecutionStore",
    "PlannerBriefError",
    "ResearchError",
    "Sandbox",
    "build_requirement_inventory",
    "build_run_outcome",
    "canonical_brief_sha256",
    "load_findings_schema",
    "load_finish_v5_schema",
    "load_planner_brief_schema",
    "make_conduct_research",
    "make_get_research_record_fn",
    "make_list_research_records_fn",
    "make_search_campaign_evidence_fn",
    "parse_planner_brief_text",
    "research",
    "run_supervisor",
    "validate_local_probes",
    "validate_planner_brief",
    "verify",
    "verify_campaign_output",
    "verify_run_probes",
]
