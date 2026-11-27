# Search Agent

A provenance-bound research and task-seed system that sits between a **Planner** (which supplies a frozen charter) and a downstream **Author Agent** (which builds and verifies the final benchmark task).

Every cited source claim is checked against a stored source snapshot, and in V5A/V5 contracts every local probe claim is checked against a captured sandbox execution snapshot. In full V5 (`--contract-version v5`), a supervisor orchestrates bounded research runs, persists a candidate draft, runs a host-gated quality review, and finalizes the exact reviewed revision by reference.

> **Status note:** Full V5 (V5A probes, V5B/V5C author-ready seed contract, progressive delegation, and host-gated draft → quality review → finalize) is implemented and covered by deterministic tests. Live V5 final acceptance is in progress and has not yet been declared passed. V5D (binary artifact transfer / target-image preflight) and programmatic cross-primary-source corroboration enforcement are deferred (not yet implemented).

## Documentation Map

- [**Architecture Guide**](docs/architecture.md) — system context, full-V5 supervisor lifecycle, research handoff, evidence & probe provenance, quality gate, module map, and non-goals.
- [**Usage Guide**](docs/usage.md) — fresh-checkout installation, `.env` and SearXNG setup, full-V5 and standalone CLI commands, flags, output layout, offline verification, and troubleshooting.
- [**Evaluation & Testing Guide**](eval/README.md) — deterministic test suite, frozen semantic regression fixtures, offline fixture review runner, rubric, and extension points.
- [**Agent Skill**](SKILL.md) — concise operational guide for coding agents invoking `search-agent`.
- [**Requirements Changelog**](docs/requirements-changelog.md) — historical development record (V1–V5).

## Architecture at a Glance

```mermaid
flowchart LR
    Planner[Planner Charter<br/>external] --> Sup[Supervisor + QualityGate<br/>host-enforced phases]
    Sup -->|conduct_research| Res[Sequential Researcher Runs<br/>web / GitHub / SO / arXiv + Docker sandbox]
    Res --> Store[(Sources, Executions &<br/>Campaign Catalog)]
    Store --> Sup
    Sup -->|draft -> review -> finalize| Seed[Verified V5 Seed<br/>18-field finish_v5.json]
    Seed --> Author[Author Agent<br/>external]
```

- **Supervisor** (`src/search_agent/supervisor.py`, `quality_gate.py`): owns campaign planning, delegates investigations via `conduct_research`, drafts candidates (`draft_campaign`), runs a mandatory critical review (`submit_quality_review`), and finalizes the exact reviewed revision (`finish_campaign`). It never runs Bash or web searches directly.
- **Researcher** (`src/search_agent/agent.py`): executes one scoped investigation per run using search/fetch tools and an optional disposable Docker sandbox, then submits structured findings verified against stored sources and (in V5A/V5) captured execution outputs.
- **Offline Verification** (`search-agent verify`): independently re-checks source quotes, probe quotes, SHA-256 hashes, charter binding, and quality-review binding against saved campaign records.

## Prerequisites & Quick Setup

- **Python 3.12+**, **Docker** (for the researcher sandbox and local SearXNG), and **Playwright Chromium** (optional JS fallback for `web_fetch`).

```bash
uv venv -p 3.12 .venv
uv pip install -e '.[dev]'
.venv/bin/playwright install chromium   # one-time, for JS-heavy web pages
cp .env.example .env                    # set OPENAI_API_KEY, OPENAI_BASE_URL, SEARCH_AGENT_MODEL
```

Start local SearXNG (required for `source="web"`):

```bash
cd searxng && cp .env.example .env && docker compose up -d && cd ..
```

## Quickest Runnable V5.1 Example

Run one supervised campaign from the exact upstream planner brief (requires `.env` credentials and SearXNG; add `--sandbox` for Docker):

```bash
.venv/bin/search-agent campaign \
  --planner-brief eval/hq/vpp-training/input/planner-brief.json \
  --campaign-id vpp-docs-example \
  --out runs/smoke-v5/vpp-docs-example \
  --campaigns-dir runs/smoke-v5/campaigns \
  --model "gpt-4.1-mini"
```

Verify the resulting campaign output offline:

```bash
.venv/bin/search-agent verify runs/smoke-v5/vpp-docs-example/vpp-docs-example.json \
  --campaigns-dir runs/smoke-v5/campaigns
```

Repeated campaigns of the same planner brief should share one `--campaigns-dir`; earlier verified selections then appear as navigation context only, never as evidence. Flags, budgets, same-brief history and the target-image checks are in [docs/usage.md](docs/usage.md). `--block SUBSTRING` (repeatable) restricts URL substrings on the supported search, fetch, evidence, record and history paths; enforcement is best-effort and is not a gateway. `--no-campaign-history` hides earlier campaigns from the model while still recording the comparison and this campaign's summary. The generic one-shot research command (`search-agent run`) and the condensed charter were retired in V5.1.

## Contract Versions

| Version | Researcher Findings | Sandbox Probes as Evidence | Supervisor Finalization |
| --- | --- | --- | --- |
| `v4` | `schemas/findings.json` | No (workspace text must be registered via `read_sandbox_file`) | Direct `finish_campaign` |
| `v5a` | `schemas/findings_v5.json` | Yes (`local_probes` checked against exact captured execution output) | Direct `finish_campaign` |
| `v5` (full V5) | `schemas/findings_v5.json` | Yes (`local_probes`) | Host-gated `draft_campaign` → `submit_quality_review` → reference-only `finish_campaign` (`schemas/finish_v5.json`) |

## Deterministic Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q -m "not docker"
.venv/bin/ruff check src tests scripts
```
