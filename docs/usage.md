# Search Agent Usage Guide

This guide covers fresh-checkout installation, configuration, running full-V5 supervised campaigns and standalone research runs, inspecting outputs, offline verification, and troubleshooting.

---

## 1. Prerequisites & Installation

**Required:**
- **Python 3.12+**
- **Docker** — required for `--sandbox` (disposable researcher container) and local SearXNG.
- **OpenAI-compatible LLM API** with tool calling.

**Optional:**
- **Playwright Chromium** — fallback renderer when static HTML `web_fetch` yields no readable text.
- **Embeddings extra** (`sentence-transformers` + `faiss-cpu`) — only needed for `semantic` or `hybrid` campaign retrieval and `semantic_relevance` search annotations.

### Fresh-checkout setup

```bash
uv venv -p 3.12 .venv
uv pip install -e '.[dev]'
# Optional: Chromium for JS-heavy pages
.venv/bin/playwright install chromium
# Optional: BGE-M3 embeddings + FAISS
# uv pip install -e '.[embeddings]'
```

If you prefer `pip` without `uv`:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

---

## 2. Configuration (`.env` and Host Services)

Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):

```bash
cp .env.example .env
```

### Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(required for primary)* | API key for the primary OpenAI-compatible endpoint. |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Primary endpoint base URL. |
| `SECONDARY_API_KEY` | *(required with `--use-secondary`)* | API key when passing `--use-secondary` to V5 scripts. |
| `SECONDARY_BASE_URL` | *(optional)* | Secondary endpoint base URL (used with `--use-secondary`). |
| `SEARCH_AGENT_MODEL` | *(required for CLI if `--model` omitted; `glm-5.3` in smoke script; `.env.example` sets `gpt-4.1-mini`)* | Default model when `--model` is omitted. |
| `SEARXNG_URL` | `http://127.0.0.1:8080` | Local SearXNG URL for `source="web"`. |
| `SEARXNG_MIN_INTERVAL_SEC` | `2` | Minimum seconds between SearXNG queries. |
| `GITHUB_TOKEN` | *(unset)* | Optional; raises GitHub API rate limits. |
| `STACKEXCHANGE_KEY` | *(unset)* | Optional; raises Stack Exchange API rate limits. |
| `SANDBOX_IMAGE` | `python:3.12-bookworm` *(listed in `.env.example`; CLI uses `--sandbox-image`)* | Docker image for the disposable researcher sandbox (`DEFAULT_IMAGE` in `sandbox.py`; pass `--sandbox-image` to override). |
| `SEARCH_AGENT_CAMPAIGNS_DIR` | `./campaigns` | Default SQLite catalog directory for standalone `--campaign`. |
| `SEARCH_AGENT_EVIDENCE_RETRIEVAL` | `hybrid` | Campaign `search_evidence` mode: `lexical`, `semantic`, or `hybrid`. |
| `SEARCH_AGENT_EMBEDDINGS` | `0` | Set to `1` to enable BGE-M3 embeddings (requires `.[embeddings]`). |
| `SEARCH_AGENT_EMBEDDING_MODEL` | `BAAI/bge-m3` | HuggingFace model name for embeddings. |
| `LLM_MIN_INTERVAL_SEC` | `0.5` | Minimum seconds between LLM calls (`0` disables pacing). |
| `LLM_MAX_RETRIES` | `4` | Extra retry attempts after transient/429 LLM failures. |
| `LLM_RETRY_BASE_SEC` | `2.0` | Initial exponential backoff base (seconds) for LLM retries. |
| `LLM_RETRY_MAX_SEC` | `30.0` | Maximum backoff cap (seconds) for LLM retries. |

> **Note:** Creating `.env` does not export variables into your interactive shell. Scripts call `load_dotenv()`, so either pass `--model <model-name>` explicitly or export `SEARCH_AGENT_MODEL` in your shell before referencing `"$SEARCH_AGENT_MODEL"`.

### Start Local SearXNG (Host Service)

SearXNG runs on the host via Docker Compose, separate from the disposable researcher sandbox container:

```bash
cd searxng
cp .env.example .env
docker compose up -d
cd ..
# Connectivity check:
curl -s "http://127.0.0.1:8080/search?q=pytorch&format=json" | head -c 200
```

---

## 3. Running Full-V5 Supervised Campaigns (Recommended)

The installed CLI (`search-agent`) exposes `run` and `verify`. Supervised campaigns are run via `scripts/smoke_v5_supervisor.py` or the Python API (`run_supervisor`).

### VPP Charter Example

```bash
.venv/bin/python scripts/smoke_v5_supervisor.py \
  --contract-version v5 \
  --charter eval/briefs/v4-vpp-divergence.json \
  --campaign-id vpp-docs-example \
  --model "gpt-4.1-mini" \
  --max-runs 3 --max-turns 24 --review-tail-turns 8 --research-turns 30
```

### Risk-Scorer Charter Example (with Secondary Provider)

```bash
.venv/bin/python scripts/smoke_v5_supervisor.py \
  --contract-version v5 \
  --charter eval/briefs/v5-risk-scorer.json \
  --campaign-id risk-scorer-docs-example \
  --use-secondary --model "<your-secondary-model>" \
  --max-runs 3 --max-turns 24 --review-tail-turns 8 --research-turns 30
```

### `smoke_v5_supervisor.py` Flags & Budget Semantics

| Flag | Default | Scope | Description |
| --- | --- | --- | --- |
| `--charter` | `eval/briefs/v4-vpp-divergence.json` | Campaign | Path to frozen Planner charter JSON. |
| `--campaign-id` | `<ver>-<charter>-smoke-1` | Campaign | Unique campaign ID. **Always use a fresh ID** to avoid colliding with prior outputs or catalog rows. |
| `--contract-version` | `v5` | Campaign | `v4`, `v5a`, or `v5` (full V5 with quality gate). |
| `--model` | `$SEARCH_AGENT_MODEL` or `glm-5.3` | Campaign | Chat-completions model with tool calling. |
| `--use-secondary` | `False` | Campaign | Use `SECONDARY_API_KEY` / `SECONDARY_BASE_URL` instead of `OPENAI_*`. |
| `--max-runs` | `3` | Campaign | **Maximum** researcher investigations (not a mandatory target). |
| `--max-turns` | `24` | Supervisor | In full V5: ordinary investigation/drafting turns. In V4/V5A: total supervisor turns. |
| `--review-tail-turns` | `8` | Supervisor (full V5) | Protected tail turns reserved for draft, quality review, revision, and finalize. Research never starts in the tail. **Total full-V5 turns = `max-turns` + `review-tail-turns` (32 by default).** |
| `--research-turns` | `30` | Per investigation | Max turns inside each researcher run (also configured in the script with `max_searches=10`, `max_reads=15`, `evidence_retrieval="lexical"`, `auto_embedder=False`). |

> **Full-V5 checkpoint resume:** Full-V5 campaigns write a checkpoint JSON for inspection, but resuming a full-V5 campaign from a checkpoint is explicitly unsupported and rejected.

---

## 4. Standalone Researcher CLI (`search-agent run`)

For single-question evidence-backed research without a supervisor:

```bash
# General evidence-backed research
.venv/bin/search-agent run "Find the exact PyTorch nn.Module.train() recursion behavior" \
  --out runs/pytorch-train-check \
  --model "gpt-4.1-mini" \
  --max-searches 8 --max-reads 12

# V5 evidence collection with Docker sandbox
.venv/bin/search-agent run "Verify CPU PyTorch 2.x deterministic matmul behavior" \
  --out runs/pytorch-det-probe \
  --purpose evidence_collection \
  --contract-version v5 \
  --sandbox \
  --model "gpt-4.1-mini"

# Legacy standalone seed generation (not full V5 supervised)
.venv/bin/search-agent run "Find a reproducible bug in pallets/click" \
  --out runs/legacy-click-seed \
  --purpose task_seed \
  --model "gpt-4.1-mini"
```

### `search-agent run` Flags

| Flag | Default | Description |
| --- | --- | --- |
| `task` | *(required)* | Research question / task string. |
| `--out` | *(required)* | New output directory (refused if a result already exists). |
| `--model` | `$SEARCH_AGENT_MODEL` | Chat-completions model. |
| `--purpose` | `None` (general research) | `task_seed` (legacy `schemas/seed.json`) or `evidence_collection` (findings-only worker). |
| `--answer-schema` | *(none)* | Custom JSON Schema file for the `answer` field. |
| `--block` | *(none, repeatable)* | URL substring to exclude from search/fetch. |
| `--max-searches` | `10` | Max search tool calls. |
| `--max-reads` | `15` | Max `web_fetch` / read calls. |
| `--sandbox` | `False` | Attach a disposable Docker sandbox. |
| `--sandbox-image` | `$SANDBOX_IMAGE` | Override Docker image. |
| `--campaign` | *(none)* | Campaign ID for historical `search_evidence`. |
| `--campaigns-dir` | `./campaigns` | Campaign catalog SQLite directory. |
| `--evidence-retrieval` | `$SEARCH_AGENT_EVIDENCE_RETRIEVAL` or `hybrid` | `lexical`, `semantic`, or `hybrid`. |
| `--contract-version` | `v4` | `v4`, `v5a`, or `v5`. |

---

## 5. Python API Integration

```python
from pathlib import Path
from openai import OpenAI
from search_agent import (
    make_conduct_research,
    make_get_research_record_fn,
    make_list_research_records_fn,
    make_search_campaign_evidence_fn,
    run_supervisor,
)

client = OpenAI()
campaigns_dir = Path("runs/my-v5/campaigns")
runs_dir = Path("runs/my-v5/runs")
charter = {...}  # validated against schemas/planner_brief.json

conduct = make_conduct_research(
    campaign_id="my-campaign-1",
    campaigns_dir=campaigns_dir,
    runs_dir=runs_dir,
    model="gpt-4.1-mini",
    client=client,
    planner_charter=charter,
    use_sandbox=True,
    contract_version="v5",
)
out = run_supervisor(
    charter=charter,
    campaign_id="my-campaign-1",
    model="gpt-4.1-mini",
    client=client,
    conduct_research_fn=conduct,
    search_campaign_evidence_fn=make_search_campaign_evidence_fn("my-campaign-1", campaigns_dir, mode="lexical"),
    get_research_record_fn=make_get_research_record_fn("my-campaign-1", campaigns_dir),
    list_research_records_fn=make_list_research_records_fn("my-campaign-1", campaigns_dir),
    contract_version="v5",
    max_attempts=3,
    max_supervisor_turns=24,
    review_tail_turns=8,
)
```

---

## 6. Output Layout, Inspection, and Author Handoff

A `smoke_v5_supervisor.py` run writes under `runs/smoke-v5/`:

```text
runs/smoke-v5/
├── campaigns/
│   └── catalog.sqlite                       # Attached runs, sources, probes, FTS5 index
├── results/
│   ├── <campaign-id>.json                   # Final output: validated, result, progress, usage, quality_gate, transcript
│   └── <campaign-id>.checkpoint.json        # Per-turn supervisor state + quality_gate snapshot
└── runs/
    └── run-<id>/
        ├── run.json                         # Run metadata & environment snapshot
        ├── result.json                      # Accepted researcher findings
        ├── transcript.json                  # Researcher conversation transcript
        ├── sources/                         # Stored text snapshots + index
        ├── executions/                      # index.jsonl + <sha256>.json captured probe outputs
        └── provider/                        # Raw per-turn LLM request/response logs
```

### Top-Level Fields in `<campaign-id>.json`
- `validated`: `true` if final validation and quality-review binding succeeded; `false` if budget/tail exhausted without a valid finish.
- `result`: the 18-field V5 seed payload plus host enrichment (`charter_sha256`, `requirement_inventory`, `verified_sources`, `verified_probes`, `quality_review_binding`).
  - `result.status`: `ready`, `incomplete_budget`, or `blocked`.
- `quality_gate`: phase history, saved candidate revisions/fingerprints, submitted reviews, and counters.
- `progress`, `usage`, `transcript`: turn counts, token totals, and full supervisor message history.

**Author Agent handoff:** Pass `result` (the seed + verified provenance) to the Author Agent—do **not** pass the raw supervisor `transcript` or any `author_only` / `verifier_only` materials to a downstream solver.

### Quick Inspection Command

Inspect a finished campaign's status, budget, review history, and token usage:

```bash
.venv/bin/python -c '
import json
d = json.load(open("runs/smoke-v5/results/vpp-docs-example.json"))
qg = d.get("quality_gate", {})
print("validated:", d["validated"], "| status:", (d.get("result") or {}).get("status"))
print("attempts:", (d.get("result") or {}).get("attempts_used"), "| usage:", d.get("usage"))
print("phase:", qg.get("phase"), "| revisions:", qg.get("revision"), "| reviews:", len(qg.get("reviews", [])))
'
```

---

## 7. Offline Verification

Re-verify a standalone run directory:

```bash
.venv/bin/search-agent verify runs/pytorch-det-probe
```

Re-verify a full-V5 supervisor campaign output (requires the preserved `campaigns/catalog.sqlite` and attached `runs/run-*` directories):

```bash
.venv/bin/search-agent verify runs/smoke-v5/results/vpp-docs-example.json \
  --campaigns-dir runs/smoke-v5/campaigns
```

- **Exit code `0`**: all source quotes, probe quotes, SHA-256 hashes, charter hash, and `quality_review_binding` match the saved records.
- **Non-zero exit code**: prints each structural, provenance, or binding mismatch.
- **Reminder:** Offline verification proves **provenance and integrity**, not that the task design is scientifically sound or leak-free.

---

## 8. Troubleshooting

- **Missing credentials / provider errors:** Check `OPENAI_API_KEY` / `OPENAI_BASE_URL` (or `SECONDARY_*` with `--use-secondary`). Inspect `runs/.../provider/*.json` for raw HTTP/model responses.
- **Docker unavailable:** `--sandbox` and `smoke_v5_supervisor.py` require a running Docker daemon. Verify with `docker ps`.
- **SearXNG empty results or rate limits:** Ensure `cd searxng && docker compose up -d` is running and `SEARXNG_URL` is reachable; increase `SEARXNG_MIN_INTERVAL_SEC` if upstream engines throttle.
- **Missing Chromium:** Run `.venv/bin/playwright install chromium` if JS-heavy `web_fetch` calls fail.
- **Embeddings fallback:** If `SEARCH_AGENT_EMBEDDINGS=1` is set without `.[embeddings]`, install `uv pip install -e '.[embeddings]'` or use `--evidence-retrieval lexical`.
- **Non-citable execution output:** Probe quotes must match captured output verbatim and cannot cite executions with `infra_error` or truncated/omitted bytes outside the captured window.
- **Exhausted budget / `validated: False`:** Check `quality_gate` and `checkpoint.json` to see whether the supervisor ran out of ordinary turns or the 8-turn review tail, or hit `OUTPUT_TRUNCATED` / `EMPTY_FINISH_PAYLOAD`.
- **Live campaign costs:** Each live V5 campaign makes many LLM calls (supervisor + up to 3 researcher runs) and can consume hundreds of thousands of tokens. Always use deterministic tests (`pytest`) before running live smokes.
