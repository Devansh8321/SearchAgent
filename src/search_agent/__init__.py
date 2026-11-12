"""Research agent whose cited claims are bound to stored sources and verbatim quotes."""

from .agent import ResearchError, research, verify
from .sandbox import Sandbox

__all__ = ["ResearchError", "Sandbox", "research", "verify"]
