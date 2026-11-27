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

The campaign result is written to `OUT/<campaign-id>.json`. Equivalent runs can use the smoke wrapper `scripts/smoke_v5_supervisor.py`, which passes the same budget defaults and one shared catalog, `<--out>/campaigns`, to every campaign it starts (override with `--campaigns-dir`). This wrapper makes live provider calls; it is not part of the offline test suite.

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
| `--block SUBSTRING` | none (repeatable) | Source restriction: a case-insensitive URL substring. Blank values are rejected before any provider call. Applies to search results, fetches, cached evidence and record lookups, and history. Scope and limits are in section 4. |
| `--no-campaign-history` | off | Withhold earlier same-brief campaigns from the model. Host comparison and this campaign's own summary are still recorded. See section 4. |
| `--sandbox` | off | Give each research run a Docker sandbox. |
| `--sandbox-image` | `python:3.12-bookworm` | Host-selected research image. The model cannot set it. |
| `--require-target-image` | off | Fail before any provider call unless `--sandbox-image` is the brief's `environment_contract.base_image` and that image is present locally. Requires `--sandbox`. |

The effective budgets, the `--block` list (`blocked_patterns`) and the history setting (`campaign_history_enabled`) are stored under `run_config` in the campaign JSON.

## 4. Same-Brief History and Target Image

**Shared catalog.** Repeated campaigns of one exact brief (same canonical brief SHA-256) must share one `--campaigns-dir` to see each other's history. The production CLI default is `OUT/campaigns`, which is per output directory, so pass the same explicit path for every campaign in a series. The smoke wrapper `scripts/smoke_v5_supervisor.py` already uses one shared default, `<--out>/campaigns`, for all campaigns under its `--out`; `--campaigns-dir` overrides it. Campaigns for other briefs are never imported.

**What is recorded.** Every campaign that writes an output leaves a summary in the catalog, labelled by status. The summary is recorded whether or not the campaign showed history to its model (see *Opt-out* below):

- `ready`: validated, finalized as `ready`, and offline-verified. Only these establish prior selections.
- `incomplete` or `failed`: kept as nonready leads. They guide exploration but establish no selection.

A summary stores, for each campaign: each primary material with its identities and its stated `intended_use`; background references kept separate from primary cases; concrete blueprint decisions (for example `difficulty_crux` and `professional_goal`); decision rationale and open gaps; each researcher investigation with what it established and its limitations kept together; and each direction. Nonready campaigns contribute their draft candidates as leads only, never as selections. Stored text is bounded and omissions are counted, not silently dropped. Each direction carries the disposition and `applicability` its researcher recorded; a reason is shown only when one was recorded. Each direction is also marked against the accepted seed (`primary`, `non_primary_in_seed`, `not_in_final_seed`, `unknown`, or `no_accepted_seed`). Absence from the seed is never read as a rejection. Historical entries carry no run, source, or execution IDs.

**Applicability.** A researcher may report, per direction, `applicability`: `supported` (a plausible qualifying material with a concrete observed basis), `incompatible` (an established substantive conflict), or `unknown`. The field is optional, is not a submit gate, and is read as `unknown` when absent or unrecognized. It is never inferred from the disposition, the reason text, or whether a source exists. Applicability is carried through the handoff and into the consolidated history as reported.

**Primary designation.** Only evidence designated by `primary_evidence_indices` on a `research_role: primary` material establishes that material's identity. The designation must be a subset of the material's `evidence_indices`. Supporting evidence never becomes a primary identity. A primary material with no designation, or whose designated evidence has no source identity (for example, probe-only evidence), is reported as `unresolved_identity`, not as a case.

**Source identity.** Identities are canonical: lowercased scheme and host, `www.` stripped, default ports dropped, trailing slash normalized, query keys sorted, and tracking parameters (`utm_*`, `fbclid`, `gclid`, `ref_src`) removed. `ref` is kept deliberately. Two URLs with the same canonical identity are the same locator. Two different locators can still be one case (a mirror or fork), and the host cannot establish that they differ.

**Diversity label (evaluation metadata only).** Each recorded campaign gets one label, printed on its final line as `diversity=`: `not_evaluated`, `ambiguous`, `reused`, or `insufficient_alternatives_established`. Deterministic code never emits `distinct`: a new locator is only a candidate, and a semantic distinction is a judgment that no deterministic check makes. The label never gates readiness.

- `not_evaluated`: not a ready seed, no prior ready selection was supplied, or no primary material was designated.
- `ambiguous`: some material has an unresolved, partial, or unseen-locator identity signal.
- `reused`: every primary identity matches a prior selection, and a qualifying alternative was examined. A qualifying alternative is a direction that has all of: a disposition of `investigated` or `selected`; `applicability` of `supported`; a nonblank reason; and a resolved source identity outside the prior primary identities. A missing, `unknown` or `incompatible` applicability, a reason alone, a source-free direction, or an unseen URL alone never qualifies.
- `insufficient_alternatives_established`: every primary identity matches a prior selection and no qualifying alternative was recorded. This is not a proof that the source space is exhausted.

**Cumulative comparison and bounded prompt.** Two views are kept apart. The comparison view covers every eligible prior record, with no recent-N cutoff. The prompt view is a bounded text block. The kickoff shows detail for the most recent ready campaigns, at most 24 identities and 24 directions, and at most 8 observation lines, within a fixed text budget. Sections are added whole or omitted with a counted note, never cut mid-line. Each saved output records exposure under `result.same_brief_history`: the eligible scope (`prior_campaign_ids`), what the prompt actually showed (`prompt_detail_campaign_ids`, `prompt_contributing_campaign_ids`), omissions by section, and a hash of the exact text. A history block in a prompt proves exposure, not that the model acted on it. Historical text is navigation guidance, not evidence, and it is never an exclusion list.

**Integrity.** A recorded entry is excluded, with a diagnostic in `rejected`, when its saved output has changed since recording, its stored summary digest does not match, its status disagrees with its contents, or its brief or campaign ID does not match. Other valid entries are unaffected. The first campaign runs with no history.

**Migration (fresh start).** Summaries written by the earlier `campaign-summary.v1` format are rejected with a "not migrated" diagnostic. They are not backfilled. To populate history, run new campaigns into a shared catalog. Old catalogs remain readable but contribute nothing.

**Opt-out (`--no-campaign-history`).** The flag controls only what the model sees. History stays on by default. With the flag: no historical text reaches the supervisor opening, the researcher kickoff or the quality-review turn; the host still loads and validates earlier summaries, still compares this campaign's selections with them, and still records this campaign's summary for later campaigns. The saved output records `campaign_history_enabled: false`, empty prompt-contributor and detail lists, zero omissions, and the digest of the empty text. The comparison fields (`prior_campaign_ids`, `comparison_*`) are unchanged, because they describe what the host compared. The flag is not a privacy or never-store option; use a separate `--campaigns-dir` for that.

**Exposure versus comparison.** `prompt_*` and `omitted_*` fields describe what the model received. `comparison_*` and `prior_campaign_ids` describe what the host compared. Only the first set is model exposure. The quality-review history block is included only when history was actually exposed, not merely when earlier campaigns exist.

**Source restrictions (`--block`).** Each `--block` value is a case-insensitive URL substring, matched with the same rule as run-level source policy. The list is recorded in `run_config.blocked_patterns`. Enforcement is best-effort and limited to these supported paths:

- live search results, and web fetches (both the requested URL and the final URL after redirects);
- the researcher's `search_evidence` hits (origin, requested and final locators), withheld before they are imported;
- the supervisor's `search_campaign_evidence`, `get_research_record` and `list_research_records`: a source is withheld by its locator or title, and an execution by its full command text;
- the campaign's source inventory, matched on each row's origin and title;
- history rendering: a material is omitted when its identity, description or contribution is blocked. When any identity linked to a campaign is blocked, that campaign's free-text decisions and observations are withheld rather than screened by guesswork. Policy omissions are counted separately from technical unsuitability and are stated in the prompt.

Limits. This is not a gateway, proxy, or egress control, and it does not intercept arbitrary network traffic, redirects outside the supported fetch check, or shell subprocess behavior. It does not screen the content of arbitrary prose, probe output, or derived summaries beyond the linkage described above. Search screening runs after retrieval, so a query can return fewer than `top_k` results. Injected callbacks passed to `run_supervisor` must apply the same list; the CLI does this through the `make_*_fn(blocked=...)` factories. Blank patterns are rejected at the CLI and dropped by the library. Comparison is never filtered by a restriction.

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
