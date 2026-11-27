---
name: search-agent
description: Run a research sub-agent that searches GitHub issues, Stack Overflow, papers and the web, optionally clones and runs code in a Docker sandbox, and returns an answer whose every evidence quote was checked against a stored source. Use when you need facts with verifiable citations, a real bug report with its repository, commits and reproduction, the passage of a standard that states a rule, or candidate formats and tools for a new task family. Do not use for a question you can answer from files already on disk.
---

# search-agent

`search-agent` runs one research task and writes a run directory, or verifies a
saved run directory / supervised campaign output. It accepts a result only when
every evidence quote occurs verbatim in a stored source and (in `v5a`/`v5`)
every local probe quote matches a captured sandbox execution output. It checks
provenance and structure, not scientific correctness: you still judge whether
the answer fits the task.

For full-V5 supervised multi-run campaigns (Planner charter → sequential
research → draft → quality review → finalize), use
`scripts/smoke_v5_supervisor.py` or `search_agent.run_supervisor` — see
`docs/usage.md` and `docs/architecture.md`.

Run every command from the directory that holds this file.

## Before the first run

```bash
test -x .venv/bin/search-agent || { uv venv -p 3.12 .venv && uv pip install -e '.[dev]'; }
uv run playwright install chromium   # once; needed for JS-page web_fetch fallback
test -n "$OPENAI_API_KEY" && test -n "$OPENAI_BASE_URL" || echo "model credentials are not set"
test -n "$SEARXNG_URL" || echo "SEARXNG_URL is not set (needed for source=web)"
```

If the credentials are not set, stop and ask the user for them. Never print
them. For `web` search, SearXNG must be up (`cd searxng && docker compose up -d`)
and `SEARXNG_URL=http://127.0.0.1:8080` set. Chromium is only used when a
static HTML fetch has no readable text. Optional: `GITHUB_TOKEN` and
`STACKEXCHANGE_KEY` raise API limits; without `GITHUB_TOKEN` keep
`--max-searches` at 8 or below. `--sandbox` needs Docker.

A run takes 1 to 5 minutes and about 100,000 to 200,000 input tokens. Give the
command a timeout of at least 15 minutes. Ask the user before starting more
than a few runs.

## Run

```bash
.venv/bin/search-agent campaign \
    --planner-brief <exact-upstream-planner-brief.json> \
    --campaign-id <fresh-id> --out runs/<new-name> --model <model> \
    [--campaigns-dir runs/<shared-catalog>] [--block <url-substring>]... \
    [--no-campaign-history] [--sandbox] [--sandbox-image <image>] \
    [--require-target-image] [--max-runs 3]
.venv/bin/search-agent verify runs/<new-name>/<fresh-id>.json \
    --campaigns-dir runs/<shared-catalog>
```

The one-shot `search-agent run` command was retired in V5.1; `campaign` takes the full frozen planner brief. Sections below on answer schemas and task text describe the retired one-shot workflow and need rewriting before reuse.

- `--out` must be a new directory for every run. A directory that holds a
  result is refused.
- `--model` is a chat-completions model with tool calling. Use the model the
  user names; `SEARCH_AGENT_MODEL` supplies a default.
- Add `--sandbox` only when the task needs code: cloning a repository, checking
  out a commit, building, running, reproducing.
- Repeated campaigns of the same planner brief should pass the same
  `--campaigns-dir` (the smoke wrapper shares one by default). Earlier verified
  selections then appear in the kickoff as navigation context. History is not
  evidence: each campaign re-establishes its own claims and never cites earlier IDs.
  The `diversity=` line is evaluation metadata; it never gates readiness, and
  deterministic code never reports `distinct`.
- `--block SUBSTRING` (repeatable) is a case-insensitive URL substring restriction. It applies to live search and fetch (including redirects), the researcher's `search_evidence`, the supervisor's evidence and record lookups, the source inventory and history. It is best-effort within those paths; it is not a gateway, and it does not screen arbitrary prose or shell subprocess behavior. See the source-restriction section of `docs/usage.md`.
- `--no-campaign-history` withholds earlier same-brief campaigns from the model only. Comparison and this campaign's own summary are still recorded, so later campaigns still see it.
- A researcher's directions may report `applicability` (`supported`, `incompatible`, `unknown`). Only `supported` with a reason and a new source identity counts as a qualifying alternative, and nothing is gated on it.

Exit code 0 prints the result as JSON. A non-zero exit with
`ResearchError: no accepted submission` means the run found nothing it could
support; there is no `result.json`.

## Write the task

One question per run. A good task states four things:

1. **What to find**, as narrowly as you can. Name the repository when you know
   it. "A closed bug in `pallets/click` where an option is displayed wrongly"
   works; "decoder boundary bugs" drifts.
2. **Where to look**: GitHub issues, Stack Overflow, papers, official
   documentation.
3. **What to quote**: "quote the symptom in the reporter's words and the root
   cause as stated by a maintainer". The agent cites what you ask it to cite.
4. **What to do in the sandbox**, step by step, when `--sandbox` is on: clone,
   find the fix commit and its parent, check out the parent, run a named test
   or a short script, report what was observed.

Ask for "up to N" items, not "exactly N". A count the sources cannot meet makes
the whole run fail.

## Write the answer schema

Without `--answer-schema` the answer is free text. To get fields you can use,
pass a JSON Schema file:

```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["issue_url", "repository", "fix_commit", "buggy_commit",
               "changed_file", "environment", "commands", "observed"],
  "properties": {
    "issue_url": {"type": "string"},
    "repository": {"type": "string"},
    "fix_commit": {"type": "string"},
    "buggy_commit": {"type": "string"},
    "changed_file": {"type": "string"},
    "environment": {"type": "string"},
    "commands": {"type": "array", "items": {"type": "string"}},
    "observed": {"type": "string"}
  }
}
```

For a list of findings use `"type": "array"` with `"minItems": 1`. Evidence is
separate from the answer and always has the same shape; do not add it to the
schema.

## Read the result

`runs/<name>/result.json` holds `answer`, `evidence` and `usage`. Each evidence
item has `claim`, `quote`, `url` and `sha256`; the source text is
`runs/<name>/sources/<sha256>.txt`.

Before you use a result:

1. Run `verify`. It must print `ok`.
2. **Check relevance yourself.** Read each claim against its quote, and the
   answer against your task. Quotes are always real; the conclusion drawn from
   them may not follow, and the item found may not be what you asked for.
3. **Read the `url` of each evidence item:**

   | `url` form | Trust as |
   | --- | --- |
   | `https://...` | the page, issue or question at that address |
   | `<origin>@<commit>:<path>` | a repository file at that commit, as reported inside the sandbox |
   | `workspace:<path>` | a file the agent may have written itself: its notes, not a source |

4. Treat the answer's own fields (commit hashes, commands, "observed") as
   claims. Rely on one only when an `https://` or `<origin>@<commit>:<path>`
   evidence item supports it, or after you re-run the command in
   `runs/<name>/workspace`.

When you report to the user, give the source URL and the quote for each fact,
and say which facts have no supporting evidence.

## When a run fails

Read `runs/<name>/transcript.json`; it is written even on failure. Look at the
tool results:

| What you see | Do this |
| --- | --- |
| most searches return `"results": []` | narrow the task; name a repository; ask for fewer conditions |
| `rate limit reached` | wait a minute, or set `GITHUB_TOKEN`, or lower `--max-searches` |
| `no searches left` before anything was read | lower the ambition of the task, not the budget |
| `SEARXNG_URL is not set` / SearXNG request failed | start `searxng/docker-compose.yml` and set `SEARXNG_URL=http://127.0.0.1:8080` |
| empty `results` on source `web` | upstream engines returned nothing; narrow the query or retry later |
| `proxy or access-control page` | that site cannot be read from here; name another source |
| `playwright install chromium` / Chromium failed | run `uv run playwright install chromium` once |
| `static and browser fetch both failed` | page needs login/OCR or is empty after JS; pick another URL |
| `no lines matched find` | page is stored; try another phrase, omit `find`, or use a question-like find for exact extracted passages |
| `quote does not occur verbatim` (+ optional `passages`) | copy the numbered window in `passages`, or `web_fetch` with `find`; do not paraphrase |

Change the task and run again in a new `--out` directory. Do not edit
`result.json` or the files under `sources/`: `verify` will fail.

## Do not

- Do not present a result you have not verified and read.
- Do not cite `workspace:` evidence as a source.
- Do not reuse an `--out` directory or delete a failed one to hide it.
- Do not ask for a reference solution to a benchmark task, and block benchmark
  repositories when the task is about one.
