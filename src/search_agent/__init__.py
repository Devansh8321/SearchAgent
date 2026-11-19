"""Research agent whose cited claims are bound to stored sources and verbatim quotes."""

from .agent import ResearchError, load_findings_schema, load_seed_schema, research, verify
from .campaign import CampaignCatalog
from .host import make_conduct_research, make_search_campaign_evidence_fn
from .outcome import build_run_outcome
from .sandbox import Sandbox
from .supervisor import run_supervisor

__all__ = [
    "CampaignCatalog",
    "ResearchError",
    "Sandbox",
    "build_run_outcome",
    "load_findings_schema",
    "load_seed_schema",
    "make_conduct_research",
    "make_search_campaign_evidence_fn",
    "research",
    "run_supervisor",
    "verify",
]
