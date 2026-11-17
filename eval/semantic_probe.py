#!/usr/bin/env python3
"""Probe real BGE-M3 semantic_relevance on live search hits (annotation only).

Cases span multiple technical domains. Each case sets its own search query and
provider; an optional research brief is kept for human review context.

Does not change provider order, drop hits, or apply a similarity cutoff.
Requires SEARCH_AGENT_EMBEDDINGS=1 and search-agent[embeddings], plus working
search backends (SearXNG / GitHub / Stack Overflow / OpenAlex as needed).

Example:
  SEARCH_AGENT_EMBEDDINGS=1 .venv/bin/python eval/semantic_probe.py \\
    --cases eval/semantic_probe_cases.jsonl --out eval/out
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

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


def _load_cases(path: Path) -> list[dict[str, Any]]:
    """Load JSONL cases or a legacy plain-text query list."""
    if path.suffix.lower() == ".jsonl":
        cases: list[dict[str, Any]] = []
        for line_no, line in enumerate(path.read_text().splitlines(), start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            row = json.loads(text)
            if not isinstance(row, dict) or "query" not in row:
                raise SystemExit(f"{path}:{line_no}: each JSONL row needs a query field")
            source = str(row.get("source") or "web")
            if source not in SEARCH_SOURCES:
                raise SystemExit(f"{path}:{line_no}: unknown source {source!r}")
            cases.append(
                {
                    "id": str(row.get("id") or f"case-{len(cases) + 1:02d}"),
                    "category": str(row.get("category") or "unspecified"),
                    "source": source,
                    "query": str(row["query"]).strip(),
                    "brief": str(row.get("brief") or "").strip(),
                }
            )
        return cases

    cases = []
    for line in path.read_text().splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        cases.append(
            {
                "id": f"q-{len(cases) + 1:02d}",
                "category": "unspecified",
                "source": "web",
                "query": text,
                "brief": "",
            }
        )
    return cases


def _slug(case: dict[str, Any], index: int) -> str:
    base = case["id"] or case["query"]
    safe = "".join(ch if ch.isalnum() else "-" for ch in base.lower())
    safe = "-".join(part for part in safe.split("-") if part)[:48] or "case"
    return f"{index:02d}-{safe}"


def _format_markdown(
    case: dict[str, Any],
    rows: list[dict],
    *,
    embed_seconds: float,
    load_seconds: float | None,
    cache_hits: int,
    cache_misses: int,
) -> str:
    lines = [
        f"# Semantic probe: {case['id']}",
        "",
        f"- category: `{case['category']}`",
        f"- search query: `{case['query']}`",
        f"- provider: `{case['source']}`",
        f"- embedding model: `{embedding_model_name()}`",
        f"- embed batch wall time: {embed_seconds:.3f}s",
        f"- model load time (once, if recorded): "
        f"{'n/a' if load_seconds is None else f'{load_seconds:.3f}s'}",
        f"- cache hits/misses this query: {cache_hits}/{cache_misses}",
        "",
    ]
    if case.get("brief"):
        lines.extend(
            [
                "## Research brief (review context)",
                "",
                case["brief"],
                "",
            ]
        )
    lines.extend(
        [
            "Scores are **topical cosine similarity** (query ↔ title+snippet), "
            "not task-worthiness and not keyword identity matching. "
            "Provider order is unchanged.",
            "",
            "| rank | title | lexical | semantic | source_type | url |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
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
        "Goal: see how semantic relevance behaves on **specific / obscure** "
        "technical problems across domains — not whether BGE-M3 matches identical keywords."
    )
    lines.append("")
    lines.append(
        "- [ ] A lower provider-rank and/or lower-semantic hit looks more "
        "**task-worthy** (given the brief) than a high-semantic survey/overview."
    )
    lines.append("- [ ] Notes:")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-domain search + BGE-M3 semantic_relevance annotations for "
            "inspection. Does not filter or reorder results."
        )
    )
    parser.add_argument(
        "--cases",
        "--queries",
        dest="cases",
        type=Path,
        default=_ROOT / "eval" / "semantic_probe_cases.jsonl",
        help="JSONL cases (id, category, source, query, brief) or legacy .txt queries",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=_ROOT / "eval" / "out",
        help="Directory for markdown + JSON tables",
    )
    parser.add_argument(
        "--source",
        default=None,
        choices=list(SEARCH_SOURCES),
        help="Override provider for every case (default: use each case's source)",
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

    cases = _load_cases(args.cases)
    if not cases:
        print(f"No cases in {args.cases}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    inner = SentenceTransformerEmbedder()
    print(f"Loading embedding model {inner.model_name!r} …", flush=True)
    inner.embed(["warmup"])
    load_seconds = inner.load_seconds
    print(f"Model ready in {load_seconds:.2f}s" if load_seconds else "Model ready.", flush=True)
    embedder = CachingEmbedder(inner)
    tracker = RunURLTracker()

    summary_path = args.out / "summary.jsonl"
    with summary_path.open("w") as summary:
        for index, case in enumerate(cases, start=1):
            provider = args.source or case["source"]
            query = case["query"]
            print(
                f"[{index}/{len(cases)}] {case['id']} ({case['category']}) "
                f"search {provider!r}: {query}",
                flush=True,
            )
            try:
                hits = search_sources(query, provider)[: max(1, args.limit)]
            except Exception as exc:
                print(f"  search failed: {exc}", file=sys.stderr)
                summary.write(
                    json.dumps(
                        {
                            "id": case["id"],
                            "category": case["category"],
                            "query": query,
                            "source": provider,
                            "brief": case.get("brief", ""),
                            "error": str(exc),
                        }
                    )
                    + "\n"
                )
                continue

            before_hits, before_misses = embedder.hits, embedder.misses
            started = time.perf_counter()
            annotated = tracker.annotate_search(
                hits, query=query, provider=provider, embedder=embedder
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

            slug = _slug(case, index)
            payload = {
                "id": case["id"],
                "category": case["category"],
                "brief": case.get("brief", ""),
                "query": query,
                "source": provider,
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
                    {**case, "source": provider},
                    rows,
                    embed_seconds=embed_seconds,
                    load_seconds=load_seconds,
                    cache_hits=q_hits,
                    cache_misses=q_misses,
                )
            )
            summary.write(
                json.dumps(
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "query": query,
                        "source": provider,
                        "file": slug,
                        "n": len(rows),
                    }
                )
                + "\n"
            )
            print(
                f"  {len(rows)} hits; embed {embed_seconds:.3f}s; "
                f"cache +{q_hits}/-{q_misses} → {args.out / slug}.md",
                flush=True,
            )

    print(f"Done. Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
