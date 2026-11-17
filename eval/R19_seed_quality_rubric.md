# R19 — Task-seed output quality rubric

Use after a `purpose=task_seed` run that already passed schema + verbatim quote checks.
Reviewers score the seed by reading `result.json` evidence, not by trusting the model’s wording alone.

## Labels

| Label | When to apply |
| --- | --- |
| **generic** | `problem` is a topic restatement (“fix distributed training”, “Improve Kubernetes”) with no concrete failure, constraint, method or observable behavior. |
| **unsupported-specific** | `problem` names versions, hardware, root causes or reproduction details that the quoted passages do not establish. |
| **good** | One concrete technical challenge; material assertions are backed by quotes; unknowns are not invented; a later construction stage still has real work. |
| **fail-clean** | No accepted seed (`ResearchError` / no `result.json`) when evidence was inadequate — preferred over a bad seed. |

## Checks (yes / no)

1. **Specificity** — Could a constructor invent a verifier without guessing what “broken” means?
2. **Evidence support** — Do the quotes actually underwrite the domain and the critical parts of `problem`?
3. **Honesty** — Are gaps labeled or omitted rather than filled with invented detail?
4. **Handoff** — No solution, tests, Dockerfile or full instruction text in `answer`.

A run fails R19 review if it is **generic** or **unsupported-specific**, even when quotes are verbatim.

## Frozen comparison set

Re-run the briefs in [`briefs/`](briefs/) after prompt or tool changes. Do not paste Terminal Bench / TB2.1 task instructions into briefs; they inspire domain coverage only.
