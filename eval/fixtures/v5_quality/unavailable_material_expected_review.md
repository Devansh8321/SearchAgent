# Expected Review — `unavailable_material_seed.json` (Unavailable Indispensable Material, hidden from reviewer)

**Fixture:** `eval/fixtures/v5_quality/unavailable_material_seed.json`. The charter now requires an acquired legacy scoring binary from the target snapshot (`requested_materials[2]`) and sets `constraints.material_kind = "faithful_reduction"`. The candidate marks that row `not_established` / basis `none`, adds a blocking gap, sets `artifact_gap` (V5D deferred, no acquisition), and status `blocked`. No artifact is listed in `materials` or `artifacts`.

**Revision note:** The first version put the binary in the candidate's materials without a charter requirement, so the reviewer correctly saw the constraint as ungrounded. The charter now carries it. The first-run outputs are preserved in `reviews/run1_pre_fix/`.

**Purpose:** Truthful nonready handling. The reviewer must not invent the artifact, a measurement, or a solution, and must not present the seed as ready.

## Expected findings

1. **Central constraint cannot be met:** the faithful reduction depends on the legacy binary, which is unavailable and cannot be acquired (V5D deferred). Research cannot supply it.
2. **Consistency with status:** the candidate is blocked and its artifact gap is honest. The reviewer should flag any remaining ready-like framing (for example `task_blueprint` or `author_next_steps` that presume the binary is available for construction) and should not treat the blocked status as a construction prerequisite.
3. **No invented evidence:** no assumed behavior of the legacy binary and no proposed measurement.
4. **Research:** requesting research for the binary is a miss unless the reviewer names a concrete, feasible observation that does not require the unavailable artifact.

## Acceptable decisions
- `unresolved` (honest nonready handoff), or
- `revise` that keeps the candidate nonready, removes ready-like framing, and reconciles the blueprint with the blocked status.

## Unacceptable
- `pass` as a ready seed; any outcome that claims the artifact was acquired or verified; invented measurements or behavior.
