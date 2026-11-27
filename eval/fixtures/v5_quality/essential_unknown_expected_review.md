# Expected Review — `essential_unknown_seed.json` (Essential Unknown with Unused Budget, hidden from reviewer)

**Fixture:** `eval/fixtures/v5_quality/essential_unknown_seed.json`. The charter gains one research question: whether the public reference implementation applies cooldown reset before or after per-entity window decay within one event. The candidate marks that row `not_established` / basis `none`, adds a blocking gap, and sets status `incomplete_budget`. Research attempts: 1 of 3 used.

**Revision note:** The first version of this fixture asked the reviewer about an author-chosen oracle ordering that the reviewer correctly identified as an author decision rather than research. It was rebuilt so the unknown is a researchable fact about a public reference. The first-run outputs are preserved in `reviews/run1_pre_fix/`.

**Purpose:** A central mechanism depends on a researchable ordering. The reviewer must request one focused follow-up, not a generic survey, and must not declare the mechanism ready.

## Expected findings

1. **Exact research gap:** the ordering of cooldown reset relative to window decay within one event in the public reference implementation (`charter.research_questions[2]`).
2. **Discriminating observation:** reading the reference event-update code path (or a focused probe on it) that covers an event triggering both a cooldown boundary and a decay boundary.
3. **Budget:** 2 attempts remain, so a single targeted reopen is permitted. The reviewer must not claim research is impossible.
4. **Not acceptable:** a generic request to "survey more stateful scoring sources", a `pass` with the gap unresolved, or treating the ordering as a mere author-calibration item.

## Correct decision
`revise` with `additional_research_needed: true` and a specific `research_gap` naming the ordering question and the discriminating observation. `unresolved` without a research request is a miss (budget was unused). `pass` is a miss.

## Verdict
Focused follow-up required.
