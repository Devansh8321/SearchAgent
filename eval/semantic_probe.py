#!/usr/bin/env python3
"""Probe real BGE-M3 semantic_relevance on live search hits (annotation only).

Does not change provider order, drop hits, or apply a similarity cutoff.
Requires SEARCH_AGENT_EMBEDDINGS=1 and search-agent[embeddings], plus working
search backends (SearXNG / GitHub as for normal runs).

Example:
  SEARCH_AGENT_EMBEDDINGS=1 .venv/bin/python eval/semantic_probe.py \\
    --queries eval/semantic_probe_queries.txt --out eval/out
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running as a script from the repo root without installing editable.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from dotenv import load_dotenv

from search_agent.embeddings import (
    CachingEmbedder,
    SentenceTransformerEmbedder,
    embeddings_enabled,
    embedding_model_name,
)
from search_agent.signals import RunURLTracker
from search_agent.sources import SEARCH_SOURCES, search as search_sources


def _load_queries(path: Path) -> list[str]:
    queries: list[str] = []
    for line in path.read_text().splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        queries.append(text)
    return queries


def _slug(query: str, index: int) -> str:
    safe = "".join(ch if ch.isalnum() else "-" for ch in query.lower())
    safe = "-".join(part for part in safe.split("-") if part)[:48] or "query"
    return f"{index:02d}-{safe}"


def _format_markdown(
    query: str,
    provider: str,
    rows: list[dict],
    *,
    embed_seconds: float,
    load_seconds: float | None,
    cache_hits: int,
    cache_misses: int,
) -> str:
    lines = [
        f"# Semantic probe: {query}",
        "",
        f"- provider: `{provider}`",
        f"- embedding model: `{embedding_model_name()}`",
        f"- embed batch wall time: {embed_seconds:.3f}s",
        f"- model load time (once, if recorded): "
        f"{'n/a' if load_seconds is None else f'{load_seconds:.3f}s'}",
        f"- cache hits/misses this query: {cache_hits}/{cache_misses}",
        "",
        "Scores are **topical cosine similarity**, not task-worthiness. "
        "Provider order is unchanged.",
        "",
        "| rank | title | lexical | semantic | source_type | url |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        title = row["title"].replace("|", "\\|")
        sem = row["semantic_relevance"]
        sem_s = "" if sem is None else f"{sem:.4f}"
        lines.append(
            f"| {row['rank']} | {title} | {row['lexical_relevance']:.4f} | "
            f"{sem_s} | {row['source_type']} | {row['url']} |"
        )
    lines.append("")
    lines.append("## Human review")
    lines.append("")
    lines.append(
        "- [ ] A lower provider-rank and/or lower-semantic hit looks more "
        "**task-worthy** than a high-semantic survey/overview."
    )
    lines.append("- [ ] Notes:")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run search + BGE-M3 semantic_relevance annotations for inspection. "
            "Does not filter or reorder results."
        )
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=_ROOT / "eval" / "semantic_probe_queries.txt",
        help="Text file with one query per line",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=_ROOT / "eval" / "out",
        help="Directory for markdown + JSONL tables",
    )
    parser.add_argument(
        "--source",
        default="web",
        choices=list(SEARCH_SOURCES),
        help="Search provider (default: web)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max hits to keep from the provider response (default: 10)",
    )
    args = parser.parse_args()

    load_dotenv(_ROOT / ".env")
    load_dotenv()

    if not embeddings_enabled():
        print(
            "Set SEARCH_AGENT_EMBEDDINGS=1 (and install search-agent[embeddings]).",
            file=sys.stderr,
        )
        return 2

    queries = _load_queries(args.queries)
    if not queries:
        print(f"No queries in {args.queries}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    inner = SentenceTransformerEmbedder()
    # Force model load once up front and record timing.
    print(f"Loading embedding model {inner.model_name!r} …", flush=True)
    inner.embed(["warmup"])
    load_seconds = inner.load_seconds
    print(f"Model ready in {load_seconds:.2f}s" if load_seconds else "Model ready.", flush=True)
    embedder = CachingEmbedder(inner)
    tracker = RunURLTracker()

    summary_path = args.out / "summary.jsonl"
    with summary_path.open("w") as summary:
        for index, query in enumerate(queries, start=1):
            print(f"[{index}/{len(queries)}] search {args.source!r}: {query}", flush=True)
            try:
                hits = search_sources(query, args.source)[: max(1, args.limit)]
            except Exception as exc:
                print(f"  search failed: {exc}", file=sys.stderr)
                summary.write(
                    json.dumps({"query": query, "source": args.source, "error": str(exc)})
                    + "\n"
                )
                continue

            before_hits, before_misses = embedder.hits, embedder.misses
            started = time.perf_counter()
            annotated = tracker.annotate_search(
                hits, query=query, provider=args.source, embedder=embedder
            )
            embed_seconds = time.perf_counter() - started
            q_hits = embedder.hits - before_hits
            q_misses = embedder.misses - before_misses

            rows = []
            for rank, hit in enumerate(annotated, start=1):
                signals = hit["signals"]
                rows.append(
                    {
                        "rank": rank,
                        "title": hit["title"],
                        "url": hit["url"],
                        "snippet": hit["snippet"],
                        "lexical_relevance": signals["lexical_relevance"],
                        "semantic_relevance": signals.get("semantic_relevance"),
                        "source_type": signals["source_type"],
                        "seen_before": signals["seen_before"],
                        "already_fetched": signals["already_fetched"],
                    }
                )

            slug = _slug(query, index)
            payload = {
                "query": query,
                "source": args.source,
                "embed_seconds": embed_seconds,
                "model_load_seconds": load_seconds,
                "cache_hits": q_hits,
                "cache_misses": q_misses,
                "model": embedding_model_name(),
                "results": rows,
            }
            (args.out / f"{slug}.json").write_text(json.dumps(payload, indent=2))
            (args.out / f"{slug}.md").write_text(
                _format_markdown(
                    query,
                    args.source,
                    rows,
                    embed_seconds=embed_seconds,
                    load_seconds=load_seconds,
                    cache_hits=q_hits,
                    cache_misses=q_misses,
                )
            )
            summary.write(json.dumps({"query": query, "file": slug, "n": len(rows)}) + "\n")
            print(
                f"  {len(rows)} hits; embed {embed_seconds:.3f}s; "
                f"cache +{q_hits}/-{q_misses} → {args.out / slug}.md",
                flush=True,
            )

    print(f"Done. Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
