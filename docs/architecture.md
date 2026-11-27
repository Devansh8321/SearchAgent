# Search Agent Architecture

This document describes the implemented architecture of `search-agent`, focusing on the full-V5 supervised workflow (`--contract-version v5`) while noting where V4 and V5A differ.

## 1. System Context and Component Flow

```mermaid
flowchart LR
    Planner[Planner Charter<br/>external] --> Host[Host & Supervisor<br/>supervisor.py / quality_gate.py]
    Host -->|conduct_research| Res[Sequential Researcher<br/>agent.py]
    Res -->|search / fetch| Prov[Web / GitHub / SO / arXiv<br/>sources.py / browser.py]
    Res -->|bash / read_sandbox_file| Sbx[Disposable Docker Sandbox<br/>sandbox.py]
    Prov --> SStore[(SourceStore<br/>sources/*.txt)]
    Sbx --> EStore[(ExecutionStore<br/>executions/*.json)]
    SStore --> Cat[(CampaignCatalog<br/>SQLite + optional FAISS)]
    EStore --> Cat
    Cat --> Host
    Host -->|draft -> review -> finalize| Fin[Finalizer & Verifier<br/>finish.py]
    Fin --> Seed[Verified V5 Seed<br/>finish_v5.json + binding]
    Seed --> Author[Author Agent<br/>external]
```

**Boundaries:**
- **Planner (external)** produces a frozen charter matching [`schemas/planner_brief.json`](../schemas/planner_brief.json). The host validates it (`planner.py`), computes `charter_sha256`, and derives the frozen `requirement_inventory`.
- **Supervisor** operates on campaign-level planning, evidence synthesis, drafting, self-review, and finalization. It never executes Bash or web searches directly; it delegates investigations to sequential researcher runs via `conduct_research`.
- **Researcher** runs one scoped investigation per call with bounded search/read/turn budgets and an optional disposable Docker sandbox.
- **Author Agent (external)** consumes the verified V5 seed to build the actual benchmark workspace, reference implementation, and verifier.

---

## 2. Full-V5 Supervisor Lifecycle and Quality Gate

In full V5 (`contract_version="v5"`), `QualityGate` (`src/search_agent/quality_gate.py`) enforces four host phases: `research`, `quality_review`, `revision`, and `finalize`. `draft_campaign` is a tool action available in `research` and `revision` (not a separate internal state). Only **one** phase-changing tool may succeed per model response; extra phase-changing calls in the same response are rejected.

```mermaid
stateDiagram-v2
    [*] --> research
    research --> quality_review : draft_campaign (structurally valid)
    quality_review --> finalize : submit_quality_review(pass)
    quality_review --> revision : submit_quality_review(revise, no research)
    quality_review --> research : submit_quality_review(revise + research_gap, budget permits)
    quality_review --> finalize : submit_quality_review(unresolved, honest nonready)
    quality_review --> revision : submit_quality_review(unresolved, ready candidate)
    revision --> quality_review : draft_campaign (structurally valid)
    finalize --> [*] : finish_campaign (exact reviewed revision passes validation)
    finalize --> revision : finish_campaign (final validation fails)
    research --> [*] : budget exhausted (fail closed, validated=False)
    quality_review --> [*] : tail exhausted (fail closed, validated=False)
    revision --> [*] : tail exhausted (fail closed, validated=False)
    finalize --> [*] : tail exhausted (fail closed, validated=False)
```

### Phase / Tool Matrix (Full V5)

| Phase | Phase-changing tools | Read-only retrieval tools | Notes |
| --- | --- | --- | --- |
| `research` | `conduct_research` (if attempts remain & in ordinary turns), `draft_campaign` | `search_campaign_evidence`, `get_research_record`, `list_research_records` | Direct `finish_campaign` is never exposed. |
| `quality_review` | `submit_quality_review` | `search_campaign_evidence`, `get_research_record`, `list_research_records` | Host injects `SUPERVISOR_QUALITY_REVIEW` with exact saved candidate JSON. |
| `revision` | `draft_campaign` | `search_campaign_evidence`, `get_research_record`, `list_research_records` | Research is closed unless reopened by a review in ordinary turns. |
| `finalize` | `finish_campaign` (reference-only: `candidate_id`, `revision`) | `search_campaign_evidence`, `get_research_record`, `list_research_records` | Resolves saved candidate by reference; checks digest + review approval. |

**Protected tail budget:** Full V5 splits supervisor turns into `max_supervisor_turns` (default `24`, ordinary investigation/drafting) + `review_tail_turns` (default `8`, protected tail) = `32` total. Research never starts in the tail. A review may reopen research only if `attempts_used < attempts_max`, `next_turn <= ordinary_turns`, and `next_turn + 3 <= total_turns` (reserving 3 turns for draft, review, and finish). If the tail is exhausted without a validated finish, the campaign fails closed (`validated: False`).

---

## 3. Research Handoff Sequence

```mermaid
sequenceDiagram
    participant Sup as Supervisor
    participant Host as Host (host.py / outcome.py)
    participant Res as Researcher (agent.py)
    participant Cat as CampaignCatalog

    Sup->>Host: conduct_research(question, ...)
    Host->>Res: research(task, charter, sandbox, ...)
    Res->>Res: search / web_fetch / bash / read_sandbox_file
    Res->>Host: submit_answer(findings + evidence + local_probes)
    Host->>Host: validate quotes (sources) & exact outputs (probes)
    Host->>Cat: attach_run(run_dir) + index sources & probes
    Host->>Sup: Automatic outcome envelope (status, findings, sources, probes, leads)
    Note over Sup,Cat: get_research_record & list_research_records are optional<br/>for historical recovery; not required for normal handoff.
```

When a researcher run completes, `outcome.py` builds a structured outcome envelope containing accepted findings, verified source summaries, verified probe summaries, and (if a run failed) diagnostic leads. The host automatically attaches the run to `CampaignCatalog` and returns the envelope directly as the `conduct_research` tool result, followed by a host post-handoff assessment note.

---

## 4. Evidence and Probe Provenance Lifecycle

```mermaid
flowchart TB
    subgraph Sources [External & Registered Text Sources]
        S1[Search hit<br/>discovery only, never citable] --> S2[web_fetch / read_sandbox_file<br/>stored in sources/*.txt]
        S2 --> S3[Citation ID src_XXXXXX<br/>+ SHA-256 hash]
        S3 --> S4[Normalized quote check<br/>whitespace/punctuation normalized]
        S4 --> S5[Cross-run reuse &<br/>offline verify]
    end

    subgraph Probes [V5A / V5 Sandbox Execution Probes]
        P1[Sandbox bash execution<br/>sandbox.py] --> P2[Captured output snapshot<br/>executions/index.jsonl + sha256.json]
        P2 --> P3[Execution ID exec_XXXXXX<br/>bounded capture, exit_code]
        P3 --> P4[Exact quote check<br/>verbatim substring, no normalization]
        P4 --> P5[Verified local_probes &<br/>offline verify]
    end
```

**Key distinctions:**
- **Discovery vs. proof:** Search snippets are discovery-only and cannot be cited. A source must be fetched (`web_fetch`) or registered from the sandbox workspace (`read_sandbox_file`) to receive a `src_XXXXXX` ID.
- **Source quotes vs. probe quotes:** Source quotes undergo light whitespace/punctuation normalization (`sources.py` / `finish.py`). Probe `output_quote` checks (`probes.py`) require an **exact** substring match against the captured execution output (with `capture_truncated` / `storage_cap_exceeded` and infra-error eligibility checks).
- **Registered workspace text vs. binary transfer:** `read_sandbox_file` registers bounded UTF-8 text files as citable sources. Binary artifact transfer and target-image preflight (V5D) are not shipped.

---

## 5. Draft, Review, and Finalization Sequence (Full V5)

```mermaid
sequenceDiagram
    participant Sup as Supervisor LLM
    participant Gate as QualityGate & Host
    participant Fin as Finalizer (finish.py)

    Sup->>Gate: draft_campaign(18-field V5 payload)
    Gate->>Gate: validate_finish_payload + canonical SHA-256 + charter_sha256
    Gate-->>Sup: ack(candidate_id, revision, fingerprint) + SUPERVISOR_QUALITY_REVIEW + exact JSON
    Note over Sup: Single model turn evaluates all 6 dimensions<br/>(not 6 separate calls)
    Sup->>Gate: submit_quality_review(candidate_id, revision, decision, 6 assessments)
    alt decision == pass (no critical_issue, no research request)
        Gate-->>Sup: phase -> finalize
        Sup->>Gate: finish_campaign(candidate_id, revision)
        Gate->>Fin: accept_finish(saved candidate payload)
        Fin->>Fin: full provenance, coverage & ready-requires-research checks
        Fin-->>Gate: attach quality_review_binding sidecar
        Gate-->>Sup: Campaign complete (validated=True)
    else decision == revise (or final validation fails)
        Gate-->>Sup: phase -> revision (or research if reopened & budget permits)
    end
```

**Important property:** The quality gate guarantees that a structured review stage occurs and binds the finalized payload's canonical SHA-256 to the approved review (`quality_review_binding`). Because the reviewer is the same supervisor model, self-review is a structural discipline, not a proof of technical correctness.

---

## 6. Module Map

| Module (`src/search_agent/`) | Responsibility |
| --- | --- |
| [`agent.py`](../src/search_agent/agent.py) | Standalone researcher loop (`research()`), tool dispatch, submission validation, `verify()`. |
| [`supervisor.py`](../src/search_agent/supervisor.py) | Multi-run supervisor loop (`run_supervisor()`), V4/V5A and full-V5 phase-gated dispatch, prompts (`SUPERVISOR_SYSTEM_V5`, `SUPERVISOR_QUALITY_REVIEW`), checkpointing. |
| [`quality_gate.py`](../src/search_agent/quality_gate.py) | Full-V5 `QualityGate` state machine, phase allowlists, candidate revision/fingerprint tracking, review validation, tail budget math, `quality_review_binding`. |
| [`host.py`](../src/search_agent/host.py) | Host factories: `make_conduct_research`, `make_search_campaign_evidence_fn`, `make_get_research_record_fn`, `make_list_research_records_fn`. |
| [`outcome.py`](../src/search_agent/outcome.py) | Builds automatic post-run outcome envelopes (`build_run_outcome`) for supervisor handoff. |
| [`planner.py`](../src/search_agent/planner.py) | Planner brief validation (`validate_planner_brief`), `canonical_charter_sha256`, `build_requirement_inventory`. |
| [`finish.py`](../src/search_agent/finish.py) | Versioned finish schemas (`schemas/finish_v5.json`), `validate_finish_payload`, cross-run citation/probe checks, `canonical_payload_sha256`, `verify_quality_review_binding`, `verify_campaign_output`. |
| [`campaign.py`](../src/search_agent/campaign.py) | SQLite `CampaignCatalog` (FTS5 + optional FAISS), run attachment, cross-run source/probe lookup. |
| [`probes.py`](../src/search_agent/probes.py) | `ExecutionStore`, bounded output capture, `validate_local_probes`, `verify_run_probes`. |
| [`sources.py`](../src/search_agent/sources.py) | Search providers (SearXNG, GitHub, Stack Exchange, arXiv), `SourceStore`, `web_fetch`, quote verification. |
| [`sandbox.py`](../src/search_agent/sandbox.py) | Disposable Docker `Sandbox` container lifecycle, `bash` execution, `read_sandbox_file`. |
| [`evidence_retrieval.py`](../src/search_agent/evidence_retrieval.py) | Retrieval mode selection (`lexical`, `semantic`, `hybrid` RRF). |
| [`signals.py`](../src/search_agent/signals.py) | Lexical and optional semantic relevance annotations on search hits (never filters hits). |
| [`embeddings.py`](../src/search_agent/embeddings.py) | Optional BGE-M3 (`sentence-transformers` + `faiss-cpu`) embedder wrapper. |
| [`llm.py`](../src/search_agent/llm.py) | `chat_completions_create` with pacing, 429 retry/backoff, and optional per-turn provider JSON logs. |
| [`browser.py`](../src/search_agent/browser.py) | Playwright Chromium fallback for JS-heavy pages in `web_fetch`. |
| [`run_meta.py`](../src/search_agent/run_meta.py) | Run metadata (`run.json`) and environment snapshot helpers. |

---

## 7. Canonical Schemas & Compact Examples

Canonical JSON Schemas live under [`schemas/`](../schemas/):
- [`schemas/planner_brief.json`](../schemas/planner_brief.json) — frozen Planner charter.
- [`schemas/findings.json`](../schemas/findings.json) / [`schemas/findings_v5.json`](../schemas/findings_v5.json) — researcher submission payloads (V4 vs. V5A/V5 with `local_probes`).
- [`schemas/finish_v5.json`](../schemas/finish_v5.json) — 18-field full-V5 supervisor seed payload.
- The legacy standalone `task_seed` schema was retired with the V5.1 contract; the only generation path takes the full upstream planner brief.

**Reference-only `finish_campaign` (full V5):**
```json
{ "candidate_id": "candidate_001", "revision": 2 }
```

**`submit_quality_review` (full V5, abbreviated):**
```json
{
  "candidate_id": "candidate_001",
  "revision": 2,
  "decision": "pass",
  "assessments": [
    { "dimension": "causal_and_evidence", "assessment": "adequate", "finding": "..." }
  ],
  "additional_research_needed": false,
  "summary": "All six dimensions adequate; ready to finalize."
}
```

---

## 8. Non-Goals and Deferred Scope

- **No final benchmark implementation:** Search Agent produces a task seed and evidence bundle; it does not build the final task repo, reference solution, or grading harness (Author Agent responsibility).
- **No guaranteed technical correctness or originality:** Host validation proves provenance and structural integrity, not scientific validity or benchmark novelty.
- **No V5D binary transfer / target preflight:** Binary artifacts cannot be transferred out of the research sandbox; tasks requiring unavailable acquired binaries must be marked `blocked` or `incomplete_budget`.
- **No sandbox-wide network source policy:** `--block` filters researcher search/fetch URLs, not arbitrary outbound connections inside the Docker container.
- **No automated cross-primary-source corroboration enforcement:** The host verifies that each cited source exists and matches its quote, and `submit_quality_review` asks the reviewer to assess `source_independence`, but there is no programmatic host-level enforcement requiring independent corroboration across multiple distinct primary source types/domains yet.
- **No full-V5 checkpoint resume:** Full-V5 checkpoints record gate state for inspection/debugging, but resuming a full-V5 campaign from a checkpoint is explicitly rejected.
