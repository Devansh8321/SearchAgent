# Evaluation & Testing Guide

Evaluation in `search-agent` is organized into four distinct layers so deterministic plumbing, offline review quality, and live campaign behavior are tested separately.

---

## 1. Deterministic Tests & Linting

Run the full non-Docker test suite and linter (zero network/LLM cost):

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q -m "not docker"
.venv/bin/ruff check src tests scripts
```

Focused V5 test suites:
- `tests/test_v5a_probes.py` — V5A execution capture, exact probe quote validation, and offline probe verification.
- `tests/test_v5bc_contract.py` — V5B/V5C 18-field schema, requirement coverage, provenance, and full-V5 protocol integration.
- `tests/test_v5_quality_review.py` — `QualityGate` phase gating, one-transition-per-turn guard, draft persistence, review validation, protected tail budget, `quality_review_binding`, and offline tamper detection.
- `tests/test_v4_finish.py`, `tests/test_v4_followups.py`, `tests/test_evidence_collection.py` — V4 and researcher regression coverage.

Docker-dependent sandbox tests (`-m docker`) require a running Docker daemon.

---

## 2. Frozen Semantic Regression Fixtures (Q2)

Frozen candidates and their recorded probe context live under [`fixtures/v5_quality/`](fixtures/v5_quality/). Expected findings are stored separately in `*_expected_review.md` and are **never** sent to the reviewer model.

```mermaid
flowchart LR
    Fix[Frozen Candidate +<br/>Recorded Probe Context] --> Runner[scripts/run_v5_fixture_reviews.py<br/>production SUPERVISOR_QUALITY_REVIEW]
    Runner -->|LLM API call| Out[reviews/*.review.json<br/>decision, 6 assessments, gate_errors]
    Out --> Grade[Manual / Independent Grading<br/>against hidden *_expected_review.md<br/>& v5_seed_quality_rubric.md]
```

**Fixtures:**
1. `synthetic_positive_seed.json` — coherent synthetic positive seed (`synthetic_expected_review.md`).
2. `rerun8_negative_bundle.json` (wrapping frozen `rerun8_negative_seed.json`) — causal mismatch (`rerun8_expected_review.md`).
3. `rerun9_weak_proof_seed.json` — plausible mechanism with weak proof, signed-zero misattribution, and public leakage (`rerun9_expected_review.md`).
4. `ordinary_calibration_seed.json` — valid seed with ordinary author calibration (`ordinary_calibration_expected_review.md`).
5. `essential_unknown_seed.json` — researchable essential unknown with unused budget (`essential_unknown_expected_review.md`).
6. `unavailable_material_seed.json` — indispensable acquired binary unavailable while V5D is deferred (`unavailable_material_expected_review.md`).

Rebuild derived fixtures deterministically (validates schemas and charters):

```bash
PYTHONPATH=src .venv/bin/python eval/fixtures/v5_quality/build_derived_fixtures.py
```

---

## 3. Offline Fixture Review Runner

`scripts/run_v5_fixture_reviews.py` runs each fixture through the production `SUPERVISOR_SYSTEM_V5` + `SUPERVISOR_QUALITY_REVIEW` prompt and the real `submit_quality_review` tool schema, then checks the tool arguments with `QualityGate.validate_review`.

> **Cost & network note:** Although "offline" relative to a live research campaign (no web search or Docker sandbox), this runner **calls the configured LLM API** and incurs token cost. It does **not** automatically score semantic quality; grading against the hidden `*_expected_review.md` files is manual/independent.

```bash
PYTHONPATH=src .venv/bin/python scripts/run_v5_fixture_reviews.py \
  --use-secondary --model "<your-model>" --tag run2
```

- Positional args: optional list of fixture filenames (defaults to all six).
- `--tag <label>`: writes `eval/fixtures/v5_quality/reviews/<stem>.<tag>.review.json` so repeat runs do not overwrite earlier outputs.

---

## 4. Planner Briefs (Charters) & Live Smoke / Acceptance Evaluation

### Planner Briefs (`eval/briefs/`)

Supervised V4/V5 campaigns take a structured **Planner Brief (charter)** JSON validated against [`schemas/planner_brief.json`](../schemas/planner_brief.json). Each charter defines:
- `domain`, `task_family`, `search_goal`
- `required_mechanisms` (mandatory technical mechanisms the task must establish)
- `research_questions` and `requested_materials`
- `constraints` (`execution_boundary`, `gpu`, `proposed_cpu_limit`, `proposed_memory_mib_limit`, `material_kind`)

At campaign start, `planner.py` validates the charter, computes `charter_sha256`, and derives the frozen `requirement_inventory` that the final V5 seed's `requirement_coverage` must account for.

**Frozen JSON charters in `eval/briefs/`:**
- [`briefs/v4-vpp-divergence.json`](briefs/v4-vpp-divergence.json) — faithful-reduction VPP train/eval stale-mode divergence task family.
- [`briefs/v5-risk-scorer.json`](briefs/v5-risk-scorer.json) — stateful black-box risk-scorer calibration/monotonicity task family.

*(The numbered markdown files `eval/briefs/01-*.md` through `10-*.md` are legacy free-text briefs for standalone `search-agent run --purpose task_seed`, not V4/V5 JSON charters.)*

Validate a custom charter before running a live campaign:

```bash
PYTHONPATH=src .venv/bin/python -c '
import json
from search_agent.planner import validate_planner_brief
validate_planner_brief(json.load(open("eval/briefs/v5-risk-scorer.json")))
print("charter valid")
'
```

### Live Smoke & Rubric Grading

Grade both the reviewer's decisions and the final seed independently against its own charter using [`v5_seed_quality_rubric.md`](v5_seed_quality_rubric.md) (8 criteria scored 0/1/2: causal coherence, evidence applicability, task independence, substantive solver work, public solvability/leakage, independent acceptance, constructibility, readiness). Always cite field paths and source/probe IDs, and report turns, attempts, review/revision counts, token usage, and any truncation. Do not average away a central contradiction or answer leakage.

---

## 5. Historical / Legacy Evaluation Helpers

### Frozen V3/V4 Briefs & Smoke Campaigns
- Legacy briefs and rubric: [`briefs/`](briefs/), [`R19_seed_quality_rubric.md`](R19_seed_quality_rubric.md).
- V3 supervisor smoke objectives: [`campaigns/v3_smoke/`](campaigns/v3_smoke/) (driver: `scripts/smoke_v3c_supervisor.py`).

### Semantic Probe (BGE-M3 Signal Inspection)
`semantic_probe.py` runs live search over [`semantic_probe_cases.jsonl`](semantic_probe_cases.jsonl) (30 cases) and attaches lexical + `semantic_relevance` annotations without reordering or filtering hits.

```bash
SEARCH_AGENT_EMBEDDINGS=1 .venv/bin/python eval/semantic_probe.py \
  --cases eval/semantic_probe_cases.jsonl --out eval/out
```

### Campaign Evidence Retrieval (Slice D)
Compares `lexical`, `semantic`, and `hybrid` retrieval on a tiny synthetic campaign:

```bash
.venv/bin/python eval/evidence_retrieval_eval.py
# Optional real BGE-M3:
SEARCH_AGENT_EMBEDDINGS=1 .venv/bin/python eval/evidence_retrieval_eval.py --real-embedder
```

---

## 6. Extension Points

- **New search provider:** Add to `src/search_agent/sources.py`, preserve discovery-only hit semantics (never citable without `web_fetch`), and add unit tests in `tests/test_sources.py`.
- **New researcher tool:** Register in `src/search_agent/agent.py`, respect sandbox/provenance boundaries, and add tests in `tests/test_agent.py`.
- **New supervisor tool:** Add to `supervisor_tools()` in `src/search_agent/supervisor.py` and explicitly classify it in `QualityGate.allowed_tools()` (`src/search_agent/quality_gate.py`) so phase gating and the one-transition-per-turn guard remain intact.
- **New contract version / schema:** Add schema under `schemas/`, update `normalize_contract_version` / `finish_schema_for_mode` in `src/search_agent/finish.py`, and keep V4/V5A behavior unchanged.
- **New Q2 fixture:** Add builder + hidden `*_expected_review.md` under `eval/fixtures/v5_quality/` and verify precheck with `build_derived_fixtures.py`.
