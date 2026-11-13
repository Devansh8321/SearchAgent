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

Private SearXNG under `searxng/` (compose: core + Valkey on `127.0.0.1:8080`).
Agent `web` search calls `SEARXNG_URL` JSON API. Same hit shape: title, URL, snippet.
GitHub issues, Stack Overflow, and OpenAlex stay on their own APIs.

Ops: `cp searxng/.env.example searxng/.env`, set `SEARXNG_SECRET`, `docker compose up -d`.
Package `.env` needs `SEARXNG_URL=http://127.0.0.1:8080`.

Perplexica note: its `academic_search` still goes through the **same SearXNG server** with engines `arxiv`, `google scholar`, `pubmed`. We keep academic on OpenAlex.

### 2. Headless Chrome as fetch fallback (no extractor)

When a plain GET / `trafilatura` returns no readable text, retry that URL in headless Chrome (Playwright), then keep the article text (Readability-style), and store that text like any other fetch.

Do **not** adopt Perplexica’s quality-mode extractor that rewrites the page into paraphrased bullets. That fights verbatim `submit`. Browser → stored full text → same quote check.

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

### 6. Still open / lower priority

- Three queries per `search` call, one budget unit per call. Useful (see `seed-click` wasting searches before `repo:`), not started yet.
- Embedding filter on snippets. Still leaning no. Dedupe identical URLs only if we merge multi-query results.
- Model that grades claim↔quote relevance. Out of scope while the seed stays loose.

## Runs that motivated this

| Run | Lesson |
| --- | --- |
| `runs/wal` | Quotes can be real while the cited site is not the one asked for |
| `runs/seed-git-pack` | Paraphrased submits until turn limit; need passage re-show, not more retries |
| `runs/seed-tar` / `seed-elf` | Official docs + verbatim quotes work |
| `runs/seed-dns` | RFC loaded; empty `content` was a bad `find`, not a failed GET |
| `runs/seed-click` | GitHub API works without a token; model must add `repo:` itself |

## Implementation order (suggested)

1. Empty-`find` note (small, local).
2. Quote-reject response includes a stored passage window.
3. Academic search: prefer OpenAlex `pdf_url` in hits.
4. ~~SearXNG behind `web` search.~~ done
5. Playwright fallback when extract_text finds nothing.
6. Multi-query `search` when we want the next search UX pass.
