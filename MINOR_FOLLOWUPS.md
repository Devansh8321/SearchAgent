# Minor followups

The starting agent already searched, fetched pages, stored them, and only accepted answers whose quotes appeared verbatim in those stores. That bar did not change.

What follows is what we layered on after live runs showed where the MVP broke down—and, where noted, work we shipped as hardening even when our comparison suite did not hit that failure. Artifacts: `runs/`, `runs/*-searxng`, `runs/*-final`.

---

## Private web search

**What was wrong.** Web search scraped a public results page. On our machine it often came back empty, so the model spent turns searching and never reading. When it did get hits, it sometimes cited a blog even when the task asked for an official site (WAL asked for sqlite.org and landed on a third-party guide).

**What we did.** `web` search now talks to a private SearXNG on loopback (`searxng/` compose, `SEARXNG_URL`). Same hit shape: title, URL, snippet. GitHub, Stack Overflow, and OpenAlex stay on their own APIs.

**What runs showed.** After the switch, WAL cited sqlite.org documentation. DNS settled on an RFC instead of a secondary article. Git packfile work that had previously died on paraphrase loops became completable once search reliably pointed at a usable unpacking write-up. Search reliability improved; picking the best URL among good hits is still the model’s job.

---

## Chromium fallback for empty / SPA HTML

**What we did.** Static GET + extract stays the default. If that path gets HTML with no usable article text (or a thin SPA shell), we retry **once** in headless Chromium and store the Readability article text like any other fetch. PDFs and the GitHub / Stack Overflow API readers never use the browser. Challenge / proxy pages are still refused. Missing Chromium is an explicit install error. The store stays full article text—no rewrite into paraphrased bullets—so the verbatim quote check still means something.

**Honest about evidence.** Our comparison suite did **not** depend on this path succeeding; we did not catch a clear “JS shell → Chromium saved the run” moment in those six tasks. This is hardening for a failure mode we designed for, not something the side-by-side reruns demonstrated.

---

## `find` that tells the truth (and only shows exact text)

**What was wrong.** On long docs (DNS / RFC style), a `find` that matched nothing still returned success with empty content. That looked like a blank page even though the source was already on disk (`seed-dns`).

**What we did.**

- Literal `find` first, as before.
- Zero hits → a clear note: nothing matched; the page is stored; try another phrase or drop `find`.
- Only for a substantial miss (question-like / longer phrase): a small host-side extractor may propose passages from that stored page. Anything that is not an exact substring of the stored text is dropped. If nothing exact remains, you still get the empty miss—not a fuzzy substitute. No new tool argument; extractor output is never stored as a source.

**What runs showed.** The empty-`find` failure was the original motivation (`seed-dns`). In the latest comparison batch we did not see that empty-content trap again; extract-on-find did appear on the ELF run.

---

## When a quote is rejected, show the real lines

**What was wrong.** On git-pack, the model kept submitting paraphrases of the same passage until it ran out of turns. The error only said the quote was not verbatim; it did not put the stored wording back in front of the model.

**What we did.** On a verbatim failure, submit can attach a short numbered window from the **already stored** source near what was attempted. The same bad quote refused again still gets that window. No extra fetch. Offline `verify` is unchanged.

**What runs showed.** Later suites finished git-pack successfully. In the latest suite, WAL, ELF, and Click also hit quote rejects, got passage windows, and then submitted accepted quotes. The feature does not pick better URLs; it helps the model copy what is already stored.

---
