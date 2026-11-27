# Requirements changelog (mirrored from SRS)

> **Current documentation:** This file preserves historical requirement decisions. For the current implemented system (including full V5), see [`README.md`](../README.md), [`docs/architecture.md`](architecture.md), [`docs/usage.md`](usage.md), and [`eval/README.md`](../eval/README.md).

The authoritative SRS markdown lives in `../Search_Agent_Plan/` (outside this git root). This file tracks decisions that affect the `search-agent` implementation so PRs remain auditable.

## v0.4.1 — R12/R13 search annotations (this slice)

| ID | Decision | Implementation note |
|---|---|---|
| **R12** | Keep, simplify | `signals.py`: `lexical_relevance` (heuristic) + `matched_terms` + `source_type`. Provider order unchanged. **Semantic embeddings deferred** — do not report R12 as fully complete. |
| **R13** | Keep, simplify | Run-scoped `seen_before` / `already_fetched` on search hits. History awareness only — **not** full evidence-novelty detection. |
| **R03** | Removed | No ranking engine / candidate registry product. Tiny URL set exists only for R13. |
| **R11** | Absorbed into R12 | Never discard a valid hit solely for low lexical/semantic similarity. |
| **R14** | Absorbed into R19 | Topic vs task-worthiness stays seed-adequacy review. |
| **R15** | Removed | Revisit via tool history; no `list_candidates` unless a real limit appears. |

### Flag semantics

- `seen_before`: discovered in an **earlier search call** this `research()` run; annotate whole batch against a **pre-batch snapshot**.
- `already_fetched`: successful **`web_fetch`** acquisition this run (including cache re-read). **`read_file` does not set it.**
- Direct `web_fetch` must **not** add the URL to the seen-search set (`mark_web_fetched` updates only `_web_fetched`).

## Slice 1 — Source provenance (R05 / NFR-04) + R13 correction

| ID | Status | Change |
|---|---|---|
| **R05 / NFR-04** | Improved | `SourceStore` separates content SHA-256 files from per-origin occurrence records (`src_NNNNNN`). Distinct URLs with identical text keep distinct `source_id` / citation `url` values while sharing one `.txt` snapshot. Records store `kind`, `requested_url`, `final_url`. |
| **R13** | Edge case fixed | `mark_web_fetched` no longer marks URLs as search-seen. |

## Slice 2 — R12 semantic_relevance signal (BGE-M3)

| ID | Status | Change |
|---|---|---|
| **R12** | Semantic annotation added | Optional `signals.semantic_relevance` = cosine(embed(query), embed(title+snippet)) via self-hosted **BAAI/bge-m3** (`SEARCH_AGENT_EMBEDDINGS=1`, extra `search-agent[embeddings]`). **Prioritization only** — no hard top-k cutoff, no hit dropping, provider order preserved. Field omitted when embeddings are off or fail. |
| **R09 FAISS** | Not in this slice | Session chunk retrieval remains later; do not confuse with search-candidate scoring. |

## Semantic signal evaluation (cache + probe)

| Item | Change |
|---|---|
| **Run-scoped cache** | `CachingEmbedder` wraps the live encoder; batch-encodes only text misses; `research()` wraps injected embedders too. |
| **Probe** | `eval/semantic_probe.py` + `eval/semantic_probe_queries.txt` write inspectable tables under `eval/out/` with real BGE-M3 when enabled. No ranking policy change. |
| **Review** | `eval/README.md` human checklist: flag task-worthy low-rank/low-semantic hits vs high-semantic surveys. |

## Slice C — Campaign evidence memory (R09 / NFR-05)

Handoff vocabulary: **campaign** (not chat-session) is the only grouping above runs.
Authoritative design: `Search_Agent_v2_Campaign_Memory_Handoff_2026-11-17.md`.

| Stage | Status | Change |
|---|---|---|
| **C1** | Done | Unique `run_id`, `run.json` lifecycle/outcome manifest; refuse reuse of populated `out_dir` (not only `result.json`). Failed runs keep sources. |
| **C2** | Done | SQLite `CampaignCatalog` under `./campaigns` (or `--campaigns-dir`): manual `attach_run`, hash-checked snapshot import with original `captured_at` + lineage; `web_fetch(refresh=true)` for freshness checks/new versions. `workspace:` origins excluded from auto index. |
| **C3** | Done | LLM tool `search_evidence(query, top_k)` when `--campaign` / `campaign_id` is set; FTS5 lexical passages from prior campaign runs; register into active `SourceStore` before citation. |
| **C3 FTS tighten** | Done | `search_passages`: OR-joined tokens (not AND), `ORDER BY bm25(passages)`, over-fetch then dedupe so `top_k` is distinct sources. |

Outcome-agnostic reuse: catalog eligibility is integrity/provenance, not presence of `result.json`.

## Slice D — Semantic campaign retrieval

| Stage | Status | Change |
|---|---|---|
| **D1** | Done | Explicit `CampaignCatalog.rebuild_semantic_index(campaign_id, embedder)` (not inside `attach_run`). Per-campaign `IndexFlatIP` + sibling JSON manifest (`faiss_id → run/source/lines/sha`, `model_name`, `index_version`). Load rejects FAISS/manifest count or version mismatches. `faiss-cpu` on `search-agent[embeddings]`. |
| **D2** | Done | Host mode `SEARCH_AGENT_EVIDENCE_RETRIEVAL` / `research(..., evidence_retrieval=...)` / CLI `--evidence-retrieval`: `lexical` \| `semantic` \| `hybrid` (default **hybrid**). Hybrid merges FTS + FAISS with simple RRF (`k=60`) then distinct-source `top_k`. Semantic/hybrid fall back to lexical when embedder/index missing or fails. Mode is never a tool arg. |
| **D3** | Done | Offline harness `eval/evidence_retrieval_eval.py` compares the three modes (exact id, paraphrase, latency) on a tiny synthetic campaign. Observational — no SLOs yet. |

FTS tighten already landed in C3; no further FTS milestone in D unless eval shows need.

## V3 — Supervisor-orchestrated evidence campaigns

| Stage | Status | Change |
|---|---|---|
| **V3-A** | Done | Sequential supervisor loop with three tools (`conduct_research`, `search_campaign_evidence`, `finish_campaign`); awaited automatic handoff; mocked research in tests. |
| **V3-B** | Done | Additive `purpose=evidence_collection`: dedicated prompt, `submit({findings})` only (empty allowed), host `build_run_outcome` adapter matching Slice A envelope. No `unresolved_questions`. V2 `task_seed` unchanged. |
| **V3-C** | Done | Host `make_conduct_research` awaits real evidence_collection runs, auto-attaches sources, returns Slice A handoff; catalog-backed `search_campaign_evidence`; at most one `conduct_research` per supervisor turn (`parallel_tool_calls=False` + host guard). |

Hardening (post V3-C smoke): shared `llm.chat_completions_create` adds light inter-call pacing (`LLM_MIN_INTERVAL_SEC`, default 0.5s) and exponential 429 backoff (`LLM_MAX_RETRIES`, default 4) for supervisor + researcher chat calls.

Provider turn logs: each successful logical `chat.completions.create` writes one JSON file with full request (including `tools` schemas), response message/usage, and any 429 retry metadata. Researchers: `runs/<run_id>/provider/researchNN_TTTT.json` (host attempt index; standalone default `research01`). Supervisor: `results/<campaign_id>/provider/supervisor_TTTT.json` (beside checkpoint). Numbering is contiguous across agent-loop and extractor calls for a research invocation; retries do not create extra files.

Sandbox prompt hardening: `SANDBOX_SYSTEM` teaches an optional two-path workflow (web/docs via `web_fetch` vs repo/code via `bash` then `read_file` on a real `/work` path). Tool descriptions state `src_NNNNNN` is not a filesystem path; `bash` stdout is not citable. `EVIDENCE_SYSTEM` requires contiguous verbatim 16–1000-character quotes (no paraphrase / `...` splice). Host error for unknown ids is `source_id was not registered in this run`.

Tool-boundary recovery: model-facing reader renamed to `read_sandbox_file` (store kind stays `read_file`). `bash`/`web_fetch` descriptions and successful responses add `source_type` (`web` / `sandbox_file` / `campaign_evidence`). Path mistakes return structured `{error,message,recovery}` (source_id/URL/missing/safety). Submit refusals return per-finding codes, `valid_indices`, and recovery text. `SANDBOX_SYSTEM` is a short investigation policy; `EVIDENCE_SYSTEM` SUBMISSION covers quote salvage. Supervisor `GROUNDED SYNTHESIS` blocks unsupported cross-product claims.

Proactive repo investigation: `SANDBOX_SYSTEM` positively encourages clone/inspect when source would resolve uncertainty (keeps “no clone without research purpose” + path/source_id boundary + one short workflow example). `EVIDENCE_SYSTEM` METHOD states implementation-level evidence is a valuable method, not a docs fallback. Supervisor DELEGATION may request repository/implementation inspection for concrete software failures when that closes a gap; still must not prescribe code inspection when existing evidence suffices.

## V4 — planner contracts (provisional local handoff)

| Increment | Status | Change |
|---|---|---|
| **V4-A** | Done | Condensed Issue #1 `planner_brief` intake beside legacy string objectives; `investigation_summary` required on evidence_collection submit/handoff; host kickoff stubs for charter. |
| **V4-B** | Done | Optional source `title` in `index.jsonl`; campaign title inventory in researcher kickoff; supervisor/researcher prompts for charter-driven iterative investigation + historical reuse. |
| **V4-C** | Done | Provisional finish fields (`requirement_coverage`, `materials`, `construction_direction`); READY gates; cross-run citation checks via campaign catalog; same-turn finish+conduct guard; last-attempt READY allowed; `scripts/smoke_v4_supervisor.py`. |

**Provisional / deferred:** full Pi Author seed schema, `/research` artifacts + inspection manifests, cross-execution diversity ledger, Pi harness migration. Output is a local construction-oriented handoff, not HQ `submit_task` QC acceptance.

V3-D gap (cross-run finish quote verification) is closed inside V4-C for planner-mode campaigns when `campaigns_dir` is supplied.
