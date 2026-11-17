# Requirements changelog (mirrored from SRS)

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
