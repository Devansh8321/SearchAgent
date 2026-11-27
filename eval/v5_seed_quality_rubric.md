# Search Agent V5 — Campaign Seed Quality Rubric

This rubric evaluates consolidated V5 supervisor campaign outputs (`contract_version: "5.0"`) for downstream Author Agent readiness. It sits alongside — and does **not** replace — `eval/R19_seed_quality_rubric.md` (which targets standalone `purpose=task_seed` outputs).

Host validation (`validated=True`, `offline_verify=ok`) proves structural schema compliance, verbatim source/probe provenance, and requirement coverage bookkeeping. It does **not** prove technical coherence, source independence, or task quality. Use this rubric for manual review and fixed-fixture regression evaluation, not as a runtime deterministic gate.

## Scoring Scale (Per Dimension)

- **0 — Deficient:** Critical failure or contradiction that invalidates the seed for authoring.
- **1 — Needs refinement:** Partially sound, but has material ambiguity, leakage, overclaiming, or field misuse that should be tightened before authoring.
- **2 — Adequate for authoring:** Coherent, grounded, and constructible without blocking semantic defects.

## Dimensions

| Dimension | What Adequate (2) Means | Critical Issue Examples (0) |
|---|---|---|
| **1. Causal / technical coherence** | Initial state, triggering operations, incorrect state or input/output relationship, observable consequence, and intended corrected behavior agree and satisfy mandatory charter mechanisms. | Contradicted state transition (e.g., probe shows parent `.eval()` does not change unregistered chunks while blueprint assumes it does); impossible premise. |
| **2. Evidence applicability** | Cited sources and probes actually support the claimed scope, version, and settings; estimates and provisional tolerances are labeled honestly; pinned revisions fetch revision-addressed bytes. | Fabricated or contradictory citation; moving-branch `/main/` fetch claimed as pinned bytes; small component probe generalized to full task determinism or untested thread/version settings. |
| **3. Independent task design** | Grounded in independent technical references (upstream code, docs, papers, issues) with no construction dependency on existing benchmark-instance answers, solutions, or verifiers. | Existing benchmark PR/solution/verifier used as design template or source of patch locations, thresholds, or exploits. |
| **4. Substantive solver work** | `task_blueprint.dependent_work` describes meaningful solver reasoning and implementation milestones aligned with the charter; `author_next_steps` holds author construction/calibration work. | Trivial or circular solver task; `dependent_work` misused to list Author Agent build steps; artificial difficulty unrelated to charter. |
| **5. Public solvability and disclosure** | `seed.draft_instruction` and all `solver_visible` materials together give a solvable public assignment (context, writable edit scope, observable behavior, deliverables) without revealing intended discovery or private answers. | Inaccessible required oracle with no diagnostic signal; public instruction or visible reference material explicitly states the root cause or exact fix. |
| **6. Independent acceptance** | `acceptance_evidence` specifies independently observable technical correctness (trusted execution/inspection, discriminating and held-out cases, invariants) isolated from solver edits. | Solver-emitted success flags, output formatting, or nonzero-gradient checks alone treated as proof; verifier blindly trusts solver-controlled scripts. |
| **7. Author constructibility** | `initial_state`, `materials`, `draft_instruction`, `deliverables`, `acceptance_evidence`, `runtime_dependencies`, `required_tools`, `resource_proposal`, and `author_next_steps` describe one consistent, feasible task within hard charter constraints. | Required unavailable material; unprivileged runtime requiring root/site-packages traps; contradictory edit-scope or runtime assumptions. |
| **8. Readiness judgment** | Essential prerequisites are resolved before `status="ready"`; nonessential gaps and normal author-stage calibration are qualified honestly in `open_gaps`, `limitations`, and `confidence`. | `status="ready"` despite an unresolved central contradiction or missing essential prerequisite; fake completeness. |

## Review Protocol

1. **Assess against stored artifacts, not acceptance status:** Check claims against the stored `verified_sources`, `verified_probes`, execution commands/outputs, and frozen `charter`.
2. **Report per-dimension reasoning with concrete references:** Cite exact field paths, `run_id`/`source_id`, or `execution_id` values.
3. **No universal sum threshold:** Do not reduce the review to a single total score. A **0** in central coherence, independence/provenance, solvability, essential constraints, or independent acceptance blocks authoring until revised.
4. **Preserve proportional readiness:** A missing optional issue report, zero downloaded artifacts for a valid `faithful_reduction` / synthetic design, or normal author-stage calibration is **not** a defect when honestly qualified.
