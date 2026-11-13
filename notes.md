# Notes

Brainstorm and decisions. Implemented work should land in commits, not only here.

## Keep

Checking only the quote is the right bar for this agent. A quote must be a real passage of a page this run stored. Whether the quote supports the claim stays a human read. A second model that grades the claim would be a different product.

The answer stays small: `domain` and `problem`, shaped by `schemas/seed.json`. The quotes stay in `evidence`.

No separate writer. `submit` already writes the answer with checked quotes.

## What a pass already is

A pass is one model call. The model returns tool calls, Python runs them in order, and each result is appended to the conversation. The next pass sees that history. This repeats until `submit` is accepted or 30 passes pass.

The model can already call `search` several times in one pass. Each call is one query string and one source, and spends one search from the budget of 10. Hits are title, URL, and snippet only. Snippets are leads, not evidence.

## Decisions (from live runs + Perplexica)

### 1. SearXNG instead of `ddgs` for `web` — done

**Motivation (why we switched):** `ddgs` scraped a public search page with no API key and returned results only ~25–75% of the time on the development host; empty searches burned turns before any `web_fetch`. Local SearXNG is a small server on `127.0.0.1` with a stable JSON API (`/search?format=json`). Same hit shape (title, URL, snippet). Only `web` changed; GitHub / Stack Overflow / OpenAlex stayed on their APIs.

**Shipped:** `searxng/` compose (core + Valkey on `127.0.0.1:8080`), `SEARXNG_URL` in package `.env`, limiter off for loopback. Side-by-side reruns confirmed web hits are usable; source *choice* is still the model’s job.

Ops: `cp searxng/.env.example searxng/.env`, set `SEARXNG_SECRET`, `docker compose up -d`.

### 2. Headless Chrome / Chromium scraper as fetch fallback — done

**Shipped:** `browser.py` (lazy Playwright sync Chromium + `readability-lxml`), hooked from `fetch_text` when static HTML is empty or a thin SPA shell. PDF / GitHub / SO API paths unchanged. Interception runs on rendered HTML. Injectable `scrape=` for tests; optional `@pytest.mark.playwright`. One-time `playwright install chromium`. No Perplexica paraphrase extractor; stored text stays full article for verbatim `submit`.

### 3. Clearer empty `find` on `web_fetch`

A successful fetch with `find` matching zero lines today returns `ok: true`, `total_lines > 0`, and `content: ""`. That looks like a blank page (see `seed-dns` + RFC 1035).

Return an explicit note, e.g. no lines matched `find`; the page is stored (`total_lines=N`); try another phrase or omit `find`.

### 4. Repeated identical quote rejects → show the passage again

On `submit`, if the quote fails the verbatim check, do not only return the error string. Re-surface a window of the **already stored** source around what the model tried to quote (or a `find` on a distinctive substring of the failed quote). Re-reading a stored URL is free; no need to hit the network again.

If the same bad quote is submitted again unchanged, keep refusing and keep showing the stored passage so the model copies instead of paraphrasing (`seed-git-pack` loop).

### 5. Academic hits: prefer OpenAlex `pdf_url`

Keep OpenAlex for `academic`. The UI’s HTML and PDF buttons are two URLs; the API exposes both.

Today we only put `open_access.oa_url` (else DOI / id) in the hit. `oa_url` may be a landing page. Prefer a direct PDF when present:

1. `best_oa_location.pdf_url` (fallback: `primary_location.pdf_url`)
2. `open_access.oa_url`
3. DOI / OpenAlex id

Then `web_fetch` can extract the paper with `pypdf` instead of only the abs page. Scholar via SearXNG does not give that second link cleanly; OpenAlex does.

### 6. `focus` on `web_fetch`, with its own extractor prompt

Local Deep Research's `fetch_content(url, focus)` is a good way to read a long page. `focus` is the question or claim this page was opened to answer. A second model, with its own system prompt, pulls the relevant passages. That prompt is an extractor: it does not answer the task, and it does not paraphrase. One quote per line, copied as written.

`find` stays the literal line match. `focus` is for when the agent knows what it wants but not the wording on the page.

Each returned line must be a substring of the stored page before it is shown back. Drop anything that is not. The model's reply is not stored as the citable text. The research agent copies from the checked passages into `submit`, and the existing quote check still applies. Local Deep Research instructs the extractor to quote verbatim and does not perform this check.

Separate from the headless Chrome fallback. Chrome gets the text onto disk. `focus` chooses which stored passages to show.

### 7. Still open / lower priority

- Three queries per `search` call, one budget unit per call. Useful (see `seed-click` wasting searches before `repo:`), not started yet.
- Embedding filter on snippets. Still leaning no. Dedupe identical URLs only if we merge multi-query results.
- Model that grades claim↔quote relevance. Out of scope while the seed stays loose.

## Runs that motivated this

| Run | Lesson |
| --- | --- |
| `runs/wal` → `wal-searxng` | ddgs cited a blog; SearXNG cited sqlite.org |
| `runs/seed-git-pack` | Paraphrased submits until turn limit; need passage re-show, not more retries |
| `runs/seed-tar-searxng` | Found GNU docs first; abandoned after quote >1000 chars; fell back to Wikipedia |
| `runs/seed-dns` / `dns-searxng` | Bad `find` on RFC looked empty; SearXNG later hit RFC 1912 |
| `runs/seed-click` | GitHub API works without a token; model must add `repo:` itself |

## Implementation order (suggested)

1. ~~**Chromium scrape fallback.**~~ done
2. Empty-`find` note (small, local).
3. Quote-reject response includes a stored passage window.
4. Academic search: prefer OpenAlex `pdf_url` in hits.
5. ~~SearXNG behind `web` search.~~ done
6. Multi-query `search` when we want the next search UX pass.
7. `focus` on `web_fetch`: a separate extractor prompt, and drop any line that is not in the stored page.
