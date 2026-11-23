"""Test defaults: disable LLM pacing so scripted suites stay fast."""

from __future__ import annotations

import os

# Must be set before modules read env at call time (helper reads each call).
os.environ.setdefault("LLM_MIN_INTERVAL_SEC", "0")
