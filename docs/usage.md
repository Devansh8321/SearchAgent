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

## 3. Running V5.1 Supervised Campaigns (Recommended)

The CLI exposes two commands. `campaign` runs one supervised campaign from the exact upstream planner brief; `verify` re-checks saved output offline. The brief is validated before any provider call. A condensed charter is rejected with a migration message.

```bash
.venv/bin/search-agent campaign \
  --planner-brief eval/hq/vpp-training/input/planner-brief.json \
  --campaign-id vpp-docs-example \
  --out runs/smoke-v5/vpp-docs-example \
  --campaigns-dir runs/smoke-v5/campaigns \
  --model "gpt-4.1-mini" \
  --sandbox --sandbox-image python:3.12-bookworm
```

The campaign result is written to `OUT/<campaign-id>.json`. Equivalent runs can use the smoke wrapper `scripts/smoke_v5_supervisor.py`, which passes the same budget defaults.

| Flag | Default | Description |
| --- | --- | --- |
| `--planner-brief` | required | Exact upstream planner brief JSON. Exit code `2` with field paths if rejected. |
| `--campaign-id` | required | Fresh ID per campaign. Campaign IDs are the record namespace. |
| `--out` | required | Output directory: checkpoint, `runs/`, campaign JSON. Must be new per campaign. |
| `--campaigns-dir` | `OUT/campaigns` | Trusted catalog. Share one directory across repeated campaigns of the same brief to enable same-brief history. |
| `--model` | `$SEARCH_AGENT_MODEL` | Chat-completions model with tool calling. |
| `--max-runs` | `3` | Research runs (maximum, not a target). Recorded in `run_config`. |
| `--max-turns` | `24` | Ordinary supervisor turns (investigation and drafting). |
| `--review-tail-turns` | `8` | Protected tail for draft, quality review and finalization. Research never starts in the tail. |
| `--research-turns` | `30` | Turns per research run. |
| `--max-searches` / `--max-reads` | `10` / `15` | Per research run. |
| `--evidence-retrieval` | `lexical` | `lexical`, `semantic` or `hybrid`. |
| `--sandbox` | off | Give each research run a Docker sandbox. |
| `--sandbox-image` | `python:3.12-bookworm` | Host-selected research image. The model cannot set it. |
| `--require-target-image` | off | Fail before any provider call unless `--sandbox-image` is the brief's `environment_contract.base_image` and that image is present locally. Requires `--sandbox`. |

The effective budgets are stored under `run_config` in the campaign JSON.

## 4. Same-Brief History and Target Image

**Same-brief history.** Repeated campaigns of one exact brief (same canonical brief SHA-256) can share a `--campaigns-dir`. Every campaign that writes an output leaves a compact summary in the catalog, labelled by status:

- `ready`: validated, finalized as `ready`, and offline-verified. Its selected primary materials (`research_role: primary`) and their contributions (intended use, linked artifacts) are recorded with canonical source identities. Only these establish prior selections.
- `incomplete` or `failed`: kept as nonready leads. Their researcher directions and observations may guide exploration, but they establish no selection.

Each summary keeps researcher directions with the disposition the earlier researcher recorded. A reason is shown only when one was recorded. Each direction is also marked against the accepted seed (`primary`, `non_primary_in_seed`, `not_in_final_seed`, `unknown`, or `no_accepted_seed`). Absence from the seed is never read as a rejection. Historical entries carry no run, source, or execution IDs.

Each recorded campaign also gets a Section 13.4 diversity label (`distinct`, `reused`, `ambiguous`, `insufficient_alternatives_established`, or `not_evaluated`). It is evaluation metadata only and never gates readiness. The label is printed on the campaign's final line as `diversity=`.

History is never evidence: each campaign re-establishes its own claims and never cites prior IDs. A recorded entry is ignored if its saved output or its stored summary has changed since recording. The first campaign runs with no history. Campaigns for other briefs are never imported.

**Target image.** The brief's `environment_contract.base_image` is the target reference. A research sandbox has `matches_target: true` only when `--sandbox-image` equals that reference and Docker resolves a local image ID. This is recorded per run under `research_environment.runs`, together with the image ID and the declared tools observed in the container (`observed_tools`). The target-like CPU and memory limits are not applied: the deployment caps (2 CPU, 4 GiB) stand. Without access to the target image, the research sandbox is never silently substituted and no compatibility is claimed.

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
planner_brief = {...}  # the exact upstream brief; validated against schemas/planner_brief.json

conduct = make_conduct_research(
    campaign_id="my-campaign-1",
    campaigns_dir=campaigns_dir,
    runs_dir=runs_dir,
    model="gpt-4.1-mini",
    client=client,
    planner_brief=planner_brief,
    use_sandbox=True,
)
out = run_supervisor(
    planner_brief=planner_brief,
    campaign_id="my-campaign-1",
    model="gpt-4.1-mini",
    client=client,
    conduct_research=conduct,
    search_evidence_fn=make_search_campaign_evidence_fn(campaign_id="my-campaign-1", campaigns_dir=campaigns_dir, mode="lexical"),
    get_record_fn=make_get_research_record_fn(campaign_id="my-campaign-1", campaigns_dir=campaigns_dir),
    list_records_fn=make_list_research_records_fn(campaign_id="my-campaign-1", campaigns_dir=campaigns_dir),
    campaigns_dir=campaigns_dir,
    max_research_runs=3,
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

- **Exit code `0`**: all source quotes, probe quotes, SHA-256 hashes, planner brief hash, and `quality_review_binding` match the saved records.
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
