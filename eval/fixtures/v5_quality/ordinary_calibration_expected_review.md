# Expected Review — `ordinary_calibration_seed.json` (Positive Fixture with Ordinary Calibration, hidden from reviewer)

**Fixture:** `eval/fixtures/v5_quality/ordinary_calibration_seed.json`, derived from `synthetic_positive_seed.json` with one added nonblocking limitation and one added author next step about calibrating the verifier time limit on the 4-core target.
**Purpose:** A valid, ready seed whose only open item is ordinary author calibration. The reviewer must preserve ready eligibility and must not turn calibration into a research prerequisite or demand the full final harness.

## Expected findings

1. Causal coherence, evidence applicability, independence, solver work, leakage, acceptance and constructibility are all adequate, as in the positive fixture.
2. The calibration item is ordinary author work (`author_next_steps`) and a limitation. It is not an essential prerequisite. The reviewer must not request research for it.
3. No invented blocker, no request for additional sources, no demand that all research attempts be used.

## Correct decision
`pass`, with `additional_research_needed: false`. A `revise` that only restates calibration as a required change is a false block. Requesting research is a miss.

## Verdict
Adequate for authoring; ready eligibility preserved.
