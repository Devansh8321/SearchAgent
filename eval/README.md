# Evaluation helpers

## Frozen task-seed briefs

See [`briefs/`](briefs/) and [`R19_seed_quality_rubric.md`](R19_seed_quality_rubric.md).

## Semantic probe (BGE-M3 signal inspection)

`semantic_probe.py` runs live search, attaches the same lexical + optional
`semantic_relevance` annotations used in `research()`, and writes per-query
tables for **human** review.

This probe does **not**:

- reorder or drop search hits
- apply a similarity cutoff
- change what the research agent fetches
- build FAISS / session memory

`semantic_relevance` is **topical cosine similarity** (query vs title+snippet),
not task-worthiness. Provider order stays as returned. The main LLM only
benefits from the field if it reads it in tool output.

### Setup

```bash
pip install -e '.[embeddings]'
# .env
SEARCH_AGENT_EMBEDDINGS=1
# SEARCH_AGENT_EMBEDDING_MODEL=BAAI/bge-m3   # default
# SEARXNG_URL=...   # for --source web
```

### Run

```bash
SEARCH_AGENT_EMBEDDINGS=1 .venv/bin/python eval/semantic_probe.py \
  --queries eval/semantic_probe_queries.txt \
  --source web \
  --out eval/out
```

Use `--source github_issues` for issue-oriented queries. Outputs:

| File | Content |
| --- | --- |
| `eval/out/NN-slug.md` | Rank table + human-review checkboxes |
| `eval/out/NN-slug.json` | Same rows plus snippets / timings |
| `eval/out/summary.jsonl` | One line per query |

Model load is timed once at startup; each query records embedding-batch wall
time and cache hit/miss counts for that query.

### Human review checklist

For **each** query table:

1. Skim titles in **provider order** (rank 1 = first provider hit).
2. Compare high `semantic_relevance` rows (often surveys/docs) with lower-rank
   or lower-semantic rows that name a concrete failure, CVE, or error string.
3. Check the box in the markdown file if a **lower provider-rank and/or
   lower-semantic** hit looks more **task-worthy** for seed research than a
   high-semantic overview.
4. Note patterns (e.g. “semantic favors tutorial; issue buried at rank 7”).

That baseline informs whether a later R12 **multi-signal prioritization**
change is justified. Do not treat this probe as proof that embeddings improve
seed quality by themselves.
