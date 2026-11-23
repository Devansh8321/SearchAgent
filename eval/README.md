# Evaluation helpers

## Frozen task-seed briefs

See [`briefs/`](briefs/) and [`R19_seed_quality_rubric.md`](R19_seed_quality_rubric.md).

## V3 supervisor smoke campaigns

Mid-width campaign objectives for live supervisor smokes live under
[`campaigns/v3_smoke/`](campaigns/v3_smoke/) (one file per charter). Bookkeeping
and smoke inputs — not a scored harness yet. Driver:
`scripts/smoke_v3c_supervisor.py`.

## Semantic probe (BGE-M3 signal inspection)

### Why ~20–30 cases across domains?

One query cannot characterize embedding behavior. The probe uses **many
technical problem types** so we can see how `semantic_relevance` treats
specific / sometimes obscure failures versus broad surveys — not whether
BGE-M3 matches identical keywords.

Categories include distributed systems, containers, Kubernetes, filesystems,
Python/asyncio, databases, networking, ML frameworks, security, scientific
protocols, and operations. Each case specifies:

| Field | Role |
| --- | --- |
| `query` | Provider search string (what gets embedded against title+snippet) |
| `source` | `web` / `github_issues` / `stackoverflow` / `academic` |
| `brief` | Research-brief context for **human** review (not used in the cosine) |
| `category` / `id` | Grouping and stable filenames |

Cases live in [`semantic_probe_cases.jsonl`](semantic_probe_cases.jsonl) (30 rows).

### What the probe does / does not do

`semantic_probe.py` runs live search, attaches the same lexical +
`semantic_relevance` annotations used in `research()`, and writes tables for
human review.

It does **not** reorder or drop hits, apply a similarity cutoff, change fetch
policy, or build FAISS / session memory.

`semantic_relevance` is **topical cosine similarity** (search query ↔
title+snippet). Provider order stays as returned. The main LLM only benefits
if it reads the field in tool output.

### Setup

```bash
pip install -e '.[embeddings]'
# .env
SEARCH_AGENT_EMBEDDINGS=1
# SEARCH_AGENT_EMBEDDING_MODEL=BAAI/bge-m3   # default
# SEARXNG_URL=...   # for cases with source=web
```

### Run

```bash
SEARCH_AGENT_EMBEDDINGS=1 .venv/bin/python eval/semantic_probe.py \
  --cases eval/semantic_probe_cases.jsonl \
  --out eval/out
```

Optional `--source web` overrides every case’s provider. Outputs:

| File | Content |
| --- | --- |
| `eval/out/NN-id.md` | Brief + rank table + human-review checkboxes |
| `eval/out/NN-id.json` | Same rows plus snippets / timings / brief |
| `eval/out/summary.jsonl` | One line per case |

### Human review checklist

For **each** case (use the brief as the task-seed lens):

1. Skim titles in **provider order** (rank 1 = first provider hit).
2. Compare high `semantic_relevance` rows (often surveys/docs) with lower-rank
   or lower-semantic rows that name a concrete failure or error string.
3. Check the box if a **lower provider-rank and/or lower-semantic** hit looks
   more **task-worthy** than a high-semantic overview.
4. Note patterns across categories (e.g. “semantic favors tutorial; issue at rank 7”).

That multi-domain baseline informs whether a later R12 multi-signal
prioritization change is justified.

## Campaign evidence retrieval (Slice D)

Compares `lexical` / `semantic` / `hybrid` on one tiny synthetic campaign
(exact-identifier vs paraphrase queries + latency). Observational — no SLOs.

```bash
# Fake embedder (deterministic; no GPU / HF download)
.venv/bin/python eval/evidence_retrieval_eval.py

# Optional real BGE-M3
SEARCH_AGENT_EMBEDDINGS=1 .venv/bin/python eval/evidence_retrieval_eval.py --real-embedder
```

Writes `eval/out/evidence_retrieval/summary.md` and `summary.jsonl`. Expect
lexical strong on exact ids; with the fake embedder, paraphrase cases favor
semantic/hybrid. Real-model quality is a separate review pass.
