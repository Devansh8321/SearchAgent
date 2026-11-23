# search-agent

A research agent that can only cite what it actually read.

A model searches GitHub issues, Stack Overflow, papers and the web, reads the
sources, optionally clones and runs code in a sandbox, and submits an answer
with evidence. The submission is accepted only when every evidence quote occurs
verbatim in a source this run stored. A run that ends without an accepted
submission raises an error; it never returns a guess.

## Quick start

```bash
uv venv -p 3.12 .venv && uv pip install -e '.[dev]'
uv run playwright install chromium   # once; JS-page fallback for web_fetch
# copy .env.example to .env and set OPENAI_* plus SEARXNG_URL

# Private SearXNG for source=web (once)
cp searxng/.env.example searxng/.env
# set SEARXNG_SECRET=$(openssl rand -hex 32) in searxng/.env
cd searxng && docker compose up -d && cd ..

# Answer a question from sources
.venv/bin/search-agent run "How large is the SQLite WAL header? Cite sqlite.org." \
    --out runs/wal --model gpt-5.4

# Find a bug report, then check out and run the code (needs Docker)
.venv/bin/search-agent run "Find a closed bug in pallets/click where an option is \
    displayed wrongly. Check out the buggy commit and show the wrong behaviour." \
    --out runs/click --model gpt-5.4 --sandbox

# Task-seed research: fixed mission + schemas/seed.json (domain + problem)
.venv/bin/search-agent run "$(cat eval/briefs/03-distributed-nccl.md)" \
    --purpose task_seed --out runs/seed-nccl --model gpt-5.4

# Same brief in a campaign (enables search_evidence over prior attached runs)
.venv/bin/search-agent run "$(cat eval/briefs/03-distributed-nccl.md)" \
    --purpose task_seed --out runs/seed-nccl-b --model gpt-5.4 \
    --campaign nccl-research --campaigns-dir campaigns \
    --evidence-retrieval hybrid

# Re-check a finished run: file hashes and every quote
.venv/bin/search-agent verify runs/click
```

`run` options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--out DIR` | required | run directory; populated dirs (sources/transcript/`run.json`/result) are never reused |
| `--model NAME` | `$SEARCH_AGENT_MODEL` | chat-completions model with tool calling |
| `--purpose task_seed` | off | seed mission; loads `schemas/seed.json` unless `--answer-schema` is set |
| `--answer-schema FILE` | a string (or seed schema when `--purpose task_seed`) | JSON Schema the answer must match |
| `--block TEXT` | none | URL substring to exclude; repeatable |
| `--max-searches N` | 10 | search budget |
| `--max-reads N` | 15 | network read budget; re-reading a stored source is free |
| `--campaign ID` | off | host-selected campaign; enables `search_evidence` |
| `--campaigns-dir DIR` | `./campaigns` | SQLite campaign catalog root |
| `--evidence-retrieval` | `$SEARCH_AGENT_EVIDENCE_RETRIEVAL` or `hybrid` | `lexical` \| `semantic` \| `hybrid` (host-only) |
| `--sandbox` | off | give the model a Docker sandbox |
| `--sandbox-image NAME` | `python:3.12-bookworm` | sandbox image |

## How a run works

The model never touches the network or the disk. It calls tools, and the host
runs them:

| Tool | What the host does | Citable |
| --- | --- | --- |
| `search(query, source)` | queries one source; returns titles, URLs, snippets plus `signals` (lexical, optional `semantic_relevance`, `matched_terms`, `source_type`, `seen_before` / `already_fetched`); provider order unchanged; no hard filtering | no |
| `web_fetch(url, offset, find, refresh?)` | reads the URL, stores text, returns numbered lines; `refresh=true` bypasses the in-run cache (unchanged bytes → check event; changed → new snapshot) | yes |
| `search_evidence(query, top_k?)` | when `--campaign` is set: campaign passages via host mode (lexical FTS5 / FAISS / hybrid RRF); hash-checks and registers into this run | yes (after registration) |
| `bash(command)` | runs the command in the sandbox | no |
| `read_sandbox_file(path, offset, find)` | reads an existing `/work` file, stores the text (`find` as in `web_fetch`) | yes |
| `submit(answer, evidence)` | validates the answer and every evidence item | n/a |

### Campaign memory (Slice C + D)

A **campaign** is a manually chosen group of runs that may share evidence. The host
passes `--campaign`; the model never picks the campaign id. Attach finished runs
with `CampaignCatalog.attach_run(...)` (FTS only — see `src/search_agent/campaign.py`).
Each run writes `run.json` (`run_id`, outcome, timestamps). Historical passages keep
their original capture time; use `web_fetch(..., refresh=true)` when current
remote state matters.

**Retrieval modes** (host env / CLI / `research(..., evidence_retrieval=...)`; never a
tool argument):

| Mode | Behavior |
| --- | --- |
| `lexical` | FTS5 only (OR tokens + BM25; `top_k` = distinct sources) |
| `semantic` | FAISS `IndexFlatIP` over passage embeddings (BGE-M3) |
| `hybrid` | FTS + FAISS → simple RRF (`k=60`) → distinct-source `top_k` (**default**) |

Rebuild the semantic index explicitly after attaching runs (not automatic on attach):

```python
from search_agent import CampaignCatalog
from search_agent.embeddings import resolve_embedder

with CampaignCatalog("campaigns") as catalog:
    catalog.rebuild_semantic_index("nccl-research", resolve_embedder())
```

Artifacts: `campaigns/indexes/<campaign_id>.faiss` + `.manifest.json`. Inconsistent
pairs are refused. If the embedder/index is missing or fails, `semantic`/`hybrid`
fall back to lexical so the tool stays usable. Requires `pip install 'search-agent[embeddings]'`
(`sentence-transformers` + `faiss-cpu`). Light mode comparison:
`eval/evidence_retrieval_eval.py` (see `eval/README.md`).

Three rules do the work:

1. **Every source is stored before the model sees it**, once, under its
   SHA-256. Reading a source returns a `source_id`.
2. **Evidence is checked without a model.** Each item is
   `{claim, source_id, quote}`. The `source_id` must come from this run, and
   the quote (16 to 1,000 characters) must occur in the stored text. Whitespace
   and Unicode forms are normalised; word order is not.
3. **A rejected submission returns its errors** (and, on a verbatim miss, a
   numbered `passages` window from the stored source). The model may copy from
   that window or read again and resubmit until the turn limit.

Searches, reads and commands have separate budgets, so that searching cannot
use up the reads. Each tool result tells the model what is left.

## Sources

| `source` | Searched through | Read through |
| --- | --- | --- |
| `github_issues` | GitHub search API, GitHub query syntax | Issues API: the issue or pull request with its comments |
| `stackoverflow` | Stack Exchange API | Stack Exchange API: the question with its ten top-voted answers |
| `academic` | OpenAlex | the open-access URL when one exists |
| `web` | local SearXNG (`SEARXNG_URL`) | HTTP GET, then `trafilatura` (HTML) or `pypdf` (PDF); empty/SPA HTML retries once in headless Chromium + Readability |

### Local SearXNG (`web`)

`web` search calls a private SearXNG on the loopback interface. There is no
public scrape and no silent fallback.

```bash
cp searxng/.env.example searxng/.env   # set SEARXNG_SECRET
cd searxng && docker compose up -d
curl -s "http://127.0.0.1:8080/search?q=sqlite+wal&format=json" | head
```

Set `SEARXNG_URL=http://127.0.0.1:8080` in the package `.env` (loaded by the
CLI). The compose stack binds `127.0.0.1:8080` only; JSON is enabled in
`searxng/core-config/settings.yml`. Default engines: duckduckgo, brave, bing,
qwant, google (HTML scrapes — they can CAPTCHA or return “too many requests”).
SearXNG's server limiter stays off; outbound pacing uses
`SEARXNG_MIN_INTERVAL_SEC` (default 2s). GitHub, Stack Overflow, and OpenAlex
do not use SearXNG.

**Brave API (optional).** Scrape `brave` often suspends under bursty probes. For
stable web hits, add a [Brave Search API](https://api-dashboard.search.brave.com/)
key as `braveapi` in `searxng/core-config/settings.yml`, put `braveapi` in
`keep_only`, set `inactive: false`, then recreate the core container.

```yaml
# in searxng/core-config/settings.yml (keep_only + engines:)
- name: braveapi
  engine: braveapi
  api_key: "YOUR-BRAVE-API-KEY"
  inactive: false
```

**Logs.** When `web` returns empty results, check upstream engines:

```bash
docker logs searxng-core --tail 80
# or follow: docker logs -f searxng-core
```

Look for `CAPTCHA`, `too many requests`, or `access denied` on duckduckgo /
brave / google / bing. JSON answers also include `unresponsive_engines`.

GitHub and Stack Overflow go through their APIs because the HTML pages load
comments lazily or answer non-browser clients with HTTP 403. Both work without
a key at low volume:

| Variable | Without it | With it |
| --- | --- | --- |
| `GITHUB_TOKEN` | 10 searches/min, 60 reads/hour | 30 searches/min, 5,000 reads/hour |
| `STACKEXCHANGE_KEY` | 300 requests/day | 10,000 requests/day |

Only public `http(s)` hosts are fetched, and the check runs on every redirect.
A response whose title or landing path is a proxy or bot-wall page (company
proxy notification, Cloudflare challenge, "Access Denied") is refused and not
stored. The signatures are `INTERCEPTION_TITLE` and `INTERCEPTION_PATH` in
`sources.py`.

When a static GET yields HTML with no usable article text (empty extract or a
thin SPA shell), `web_fetch` retries **once** in headless Chromium and runs
Readability on the rendered page. The stored text is still the full article;
`submit` still requires a verbatim quote. PDFs and GitHub / Stack Overflow API
readers never use the browser. Install the browser binary once after deps:

```bash
uv run playwright install chromium
```

## Sandbox

With `--sandbox` the model gets `bash` and `read_sandbox_file`. `bash` runs in
one disposable Docker container per run, removed when the run ends. Only
`<out>/workspace` is shared with the host, mounted at `/work`. The model can
clone a repository, check out the commit an issue names, install, build, and
run the code.

Command output is shown to the model but is not evidence. A file becomes
citable only after `read_sandbox_file` on a real path under `/work` (not a
`source_id` or URL). The source name says what the file is:

| Source name | Meaning |
| --- | --- |
| `<origin>@<commit>:<path>` | a tracked, unmodified file of a git checkout |
| `workspace:<path>` | any other file, including one the model wrote itself |

Treat `workspace:` evidence as the model's notes. A model can redirect command
output into a file and cite it; that proves the file exists, not that the
output is what the command printed.

Container limits: your user ID, all capabilities dropped, 4 GB of memory,
2 CPUs, 300 s per command, 30 commands per run.

## Output

| File | Content |
| --- | --- |
| `result.json` | `task`, `answer`, `evidence`, `model`, `usage`; written only on success |
| `sources/<sha256>.txt` | content-addressed extracted text (shared when two origins match byte-for-byte) |
| `sources/index.jsonl` | one line per **occurrence**: `source_id` (`src_NNNNNN`), `kind`, `requested_url`, `final_url`, citation `url`, `sha256`, `fetched_at` |
| `transcript.json` | every model message and tool result; written even when the run fails |
| `workspace/` | with a sandbox: everything the model downloaded or built |

An evidence item in `result.json`:

```json
{
  "claim": "The fix returns a generic metavar when show_choices is false.",
  "quote": "if param.param_type_name == \"option\" and not param.show_choices:",
  "source_id": "src_000001",
  "url": "https://github.com/pallets/click.git@1a4d8c1bb1e8f8e214ede7223bd2c05dc2ce006a:src/click/types.py",
  "sha256": "5f0c1d2e9a7b..."
}
```

`source_id` identifies a source occurrence (origin), not the content hash.
Identical text at two URLs yields two IDs that share one `.txt` file. `verify`
recomputes each source file's hash and repeats the quote check. It needs only
the run directory.

## Python API

```python
from pathlib import Path
from search_agent import Sandbox, research, verify

out = Path("runs/click")
with Sandbox(out / "workspace") as sandbox:          # omit for a run without code
    result = research(
        "Find a closed bug in pallets/click ...",
        out_dir=out,
        model="gpt-5.4",
        answer_schema={"type": "object", "required": ["issue_url", "buggy_commit"]},
        blocked=["terminal-bench"],
        max_searches=10,
        max_reads=15,
        max_commands=30,
        sandbox=sandbox,
    )
assert verify(out) == []
```

`research` raises `ResearchError` when no submission is accepted and
`FileExistsError` when `out_dir` already holds a result.

## Use cases

A use case is a task prompt plus an `answer_schema`. No code changes. Three
that were run live during development:

| Use case | Sources | Answer schema asks for |
| --- | --- | --- |
| Bug report to reproduction | `github_issues`, sandbox | issue URL, fix commit, buggy commit, changed file, environment, commands, what was observed |
| Rule provenance | `web` | the rule, and the passage of the standard or official documentation that states it |
| Task-family discovery | `web` | formats that have a public specification and an independent validator tool, with both passages |

A seed for a later terminal task uses `--purpose task_seed` (or
`research(..., purpose="task_seed")`). That installs a trusted seed mission,
labels the user text as a research brief, and loads `schemas/seed.json`
(`domain` + `problem`) unless you pass another `--answer-schema`. Plain `run`
without `--purpose` stays general research with a string answer. Do not ask
the agent to write the instruction, the container, the tests, or a solution.
Frozen comparison briefs and the human R19 quality rubric live under `eval/`.
To inspect real BGE-M3 `semantic_relevance` on live search hits (no reordering),
see `eval/README.md` and `eval/semantic_probe.py`.

## Extend

| To add | Change |
| --- | --- |
| a search source | a branch in `search` and a name in `SEARCH_SOURCES` (`sources.py`) |
| an API-backed reader | a URL pattern and a `_read_*` function, dispatched in `fetch_text` (`sources.py`) |
| a proxy signature | `INTERCEPTION_TITLE` or `INTERCEPTION_PATH` (`sources.py`) |
| a tool | its definition in `_tools` and a branch in `run_tool` (`agent.py`) |
| your own search or reader, without editing the package | `research(search=..., fetch=...)` |

`search` is `(query, source) -> [{title, url, snippet}]` and `fetch` is
`(url, blocked) -> (final_url, text)`.

## Known limits

- **Only quotes are checked.** Whether a quote supports its claim, and whether
  the answer fits the task, is not checked. In one live run the agent returned
  a correctly quoted GitHub issue that was only loosely related to the question.
  A verbatim reject may include a `passages` window from the stored source so
  the model can copy the exact lines instead of paraphrasing again.
- **Search `signals` prioritize; they do not eliminate.** `lexical_relevance` is
  an overlap heuristic. Optional `semantic_relevance` is embedding cosine
  (default BGE-M3 when `SEARCH_AGENT_EMBEDDINGS=1` and
  `pip install 'search-agent[embeddings]'`). Provider order is unchanged; all
  hits stay available — never use similarity as a hard cutoff. `seen_before` /
  `already_fetched` are run-scoped history flags. FAISS / session memory is
  separate and not required for this signal. See `docs/requirements-changelog.md`.
- **Sandbox provenance is self-reported.** The origin URL and commit in a source
  name come from git inside the container, which the model controls. The host
  does not clone again to confirm them.
- **Sandbox paths are model-chosen.** `web_fetch` does not create `/work` files;
  `source_id`s and URLs are not filesystem paths. The host returns structured
  path errors with recovery hints, but models still sometimes guess paths or
  pass a `source_id` to `read_sandbox_file`.
- **Clone/inspect ≠ submitted findings.** With sandbox prompts that encourage
  repository investigation, researchers often clone and register real files,
  then still cite only web sources—or burn the turn budget rereading without
  `submit`. Registered sandbox text does not auto-promote into findings.
- **The sandbox is not a network boundary.** It reaches any host the machine
  can. `blocked` is applied to the command text only: it stops a plain
  `git clone` of a blocked name and nothing more determined. The workspace has
  no size limit.
- **V3 supervisor finish is structural, not provenance-verified.**
  `finish_campaign` checks shape; cross-run quote verification against
  preserved sources is not done yet (planned V3-D). Researcher briefs drive
  how deep code inspection goes; the supervisor does not run tools itself.
- **GitHub and Stack Overflow search match all words.** A sentence-like query
  returns nothing. The tool description says so, and models still do it.
- **`web` needs a running SearXNG.** If `SEARXNG_URL` is unset or the instance
  is down, web search fails with a clear error. Upstream engines can still
  return empty results when they block the instance.
- **JS-heavy pages may recover via Chromium.** Static `trafilatura` is still the
  default; empty or SPA-shell HTML falls back once to Playwright. Captchas,
  logins, and OCR-only pages are still refused. Missing Chromium is a clear
  error (`playwright install chromium`), not a silent skip.
- **`find` is literal first.** A miss returns a note (the page is still stored).
  A substantial find may call a host-side extractor; only exact page substrings
  are shown—paraphrases are dropped and the miss stands.
- **Stack Exchange once returned questions without their text** for some
  seconds. That is reported to the model as an error; the cause is unknown.
- One run is sequential and holds its transcript in memory.

## Relation to TerminalHorizon

This package is modelled on the research agent of TerminalHorizon
(arXiv 2610.13166) as reproduced in TaskForge. It shares no code with it.

| TerminalHorizon | Here |
| --- | --- |
| research tools run by the host, outside the agent sandbox | the same, as chat-completions tool calls |
| `DocumentCache` and host-issued citation IDs | `SourceStore`; `source_id` is a per-origin `src_NNNNNN`; content is SHA-256–addressed |
| `evidence_validation`: normalised verbatim quote, 16 characters minimum | `check_evidence`, the same rule |
| search gateway: several providers, a scraper pool, rate governor | one function per source, official APIs first |
| company-proxy page detection | `reject_interception`, with the same signature plus common bot walls |
| agent sandbox with proxied network | Docker container, direct network |

Not carried over: the science policy and its model-based evidence review,
line-range locations, host-measured artifacts, and the search gateway.

## Development

```bash
.venv/bin/pytest -q && .venv/bin/ruff check .
.venv/bin/pytest -q -m 'not docker and not playwright'   # skip container + live browser
.venv/bin/pytest -q -m playwright                        # needs: playwright install chromium
```

Tests use a scripted model, a fake search and fetch, canned API replies and a
fake sandbox. Default tests do not call a model or the network; the optional
`playwright` marker hits a live page.

| File | Content |
| --- | --- |
| `src/search_agent/agent.py` | the loop, tool definitions, find note/extract, quote passages, `verify` |
| `src/search_agent/signals.py` | search-hit lexical/source/optional semantic annotations and URL history flags |
| `src/search_agent/embeddings.py` | optional BGE-M3 embedder for `semantic_relevance` (hint only) |
| `src/search_agent/sources.py` | search sources, readers, interception check, source store |
| `src/search_agent/browser.py` | lazy Playwright Chromium + Readability fallback for `web_fetch` |
| `src/search_agent/sandbox.py` | the Docker container |
| `src/search_agent/__main__.py` | command line |
