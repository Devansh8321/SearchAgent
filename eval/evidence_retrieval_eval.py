#!/usr/bin/env python3
"""Light offline comparison of lexical vs semantic vs hybrid search_evidence.

Builds a tiny campaign corpus (synthetic pages), optionally rebuilds a FAISS
index with a fake or real embedder, then reports recall / latency per mode.

Observational only — no pass/fail SLOs. Real BGE-M3 quality is separate from
the fake-embedder unit tests.

Usage (from search-agent/):

  .venv/bin/python eval/evidence_retrieval_eval.py
  SEARCH_AGENT_EMBEDDINGS=1 .venv/bin/python eval/evidence_retrieval_eval.py --real-embedder
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from search_agent.campaign import CampaignCatalog  # noqa: E402
from search_agent.embeddings import resolve_embedder  # noqa: E402
from search_agent.sources import SourceStore  # noqa: E402


CORPUS = [
    (
        "run-watchdog",
        "https://github.com/ex/nccl/issues/1",
        (
            "NCCL collective watchdog timeout\n"
            "Training hangs when a rank exits during allreduce.\n"
            "ProcessGroupNCCL watchdog fired after 600000 ms.\n"
        ),
    ),
    (
        "run-oom",
        "https://github.com/ex/pytorch/issues/2",
        (
            "CUDA out of memory during dataloader prefetch\n"
            "Worker process killed with signal 9 while pinning host memory.\n"
        ),
    ),
    (
        "run-dns",
        "https://example.org/ops/dns",
        (
            "CoreDNS NXDOMAIN storms after a ConfigMap typo\n"
            "Pods fail readiness while resolving the headless service name.\n"
        ),
    ),
]

# Queries: exact identifiers favor lexical; paraphrases favor semantic.
CASES = [
    {
        "id": "exact-watchdog",
        "query": "ProcessGroupNCCL watchdog fired after 600000 ms",
        "relevant_runs": ["run-watchdog"],
        "kind": "exact_identifier",
    },
    {
        "id": "paraphrase-hang",
        "query": "distributed training hang when one GPU worker dies mid-collective",
        "relevant_runs": ["run-watchdog"],
        "kind": "paraphrase",
    },
    {
        "id": "exact-oom",
        "query": "CUDA out of memory dataloader prefetch",
        "relevant_runs": ["run-oom"],
        "kind": "exact_identifier",
    },
    {
        "id": "paraphrase-dns",
        "query": "kubernetes name resolution failures after config edit",
        "relevant_runs": ["run-dns"],
        "kind": "paraphrase",
    },
]


class FakeCampaignEmbedder:
    """Deterministic vectors: watchdog axis-x, oom axis-y, dns diagonal, queries aligned."""

    def __init__(self) -> None:
        self._passage = {
            "watchdog": [1.0, 0.0, 0.0],
            "oom": [0.0, 1.0, 0.0],
            "dns": [0.0, 0.0, 1.0],
        }
        self._query = {
            "ProcessGroupNCCL watchdog fired after 600000 ms": [0.7, 0.2, 0.1],
            "distributed training hang when one GPU worker dies mid-collective": [1.0, 0.0, 0.0],
            "CUDA out of memory dataloader prefetch": [0.1, 0.9, 0.0],
            "kubernetes name resolution failures after config edit": [0.0, 0.1, 0.9],
        }

    def _vec_for(self, text: str) -> list[float]:
        low = text.lower()
        if text in self._query:
            return list(self._query[text])
        if "watchdog" in low or "nccl" in low or "allreduce" in low:
            return list(self._passage["watchdog"])
        if "cuda" in low or "dataloader" in low or "memory" in low:
            return list(self._passage["oom"])
        if "coredns" in low or "nxdomain" in low or "headless" in low:
            return list(self._passage["dns"])
        return [0.0, 0.0, 0.0]

    def embed(self, texts):
        return [self._vec_for(t) for t in texts]


def _seed_catalog(root: Path) -> CampaignCatalog:
    catalog = CampaignCatalog(root / "campaigns")
    for run_id, url, text in CORPUS:
        out = root / run_id
        store = SourceStore(out / "sources")
        store.add(text, kind="web_fetch", requested_url=url, final_url=url)
        (out / "run.json").write_text(
            json.dumps({"run_id": run_id, "outcome": "max_turns_exhausted", "source_count": 1})
        )
        (out / "transcript.json").write_text("[]")
        catalog.register_run(
            run_id=run_id, out_dir=out, outcome="max_turns_exhausted", source_count=1
        )
        catalog.attach_run("eval-campaign", run_id)
    return catalog


def _recall_at_k(hits: list[dict], relevant: list[str]) -> float:
    if not relevant:
        return 0.0
    found = {h["original_run_id"] for h in hits} & set(relevant)
    return len(found) / len(relevant)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("eval/out/evidence_retrieval"))
    parser.add_argument(
        "--real-embedder",
        action="store_true",
        help="use resolve_embedder() (requires SEARCH_AGENT_EMBEDDINGS=1)",
    )
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()

    work = args.out / "workspace"
    if work.exists():
        import shutil

        shutil.rmtree(work)
    work.mkdir(parents=True)

    catalog = _seed_catalog(work)
    if args.real_embedder:
        embedder = resolve_embedder()
        if embedder is None:
            raise SystemExit("real embedder unavailable; set SEARCH_AGENT_EMBEDDINGS=1")
        model_note = "real"
    else:
        embedder = FakeCampaignEmbedder()
        model_note = "fake"

    catalog.rebuild_semantic_index("eval-campaign", embedder, model_name=model_note)

    rows = []
    for case in CASES:
        for mode in ("lexical", "semantic", "hybrid"):
            t0 = time.perf_counter()
            hits, used = catalog.search_evidence(
                "eval-campaign",
                case["query"],
                top_k=args.top_k,
                mode=mode,
                embedder=embedder,
            )
            ms = (time.perf_counter() - t0) * 1000
            recall = _recall_at_k(hits, case["relevant_runs"])
            rows.append(
                {
                    "case_id": case["id"],
                    "kind": case["kind"],
                    "mode": mode,
                    "mode_used": used,
                    "recall": recall,
                    "latency_ms": round(ms, 3),
                    "hit_runs": [h["original_run_id"] for h in hits],
                    "query": case["query"],
                }
            )

    catalog.close()
    args.out.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out / "summary.jsonl"
    with out_jsonl.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    # Compact markdown table
    lines = [
        f"# Evidence retrieval eval ({model_note} embedder)",
        "",
        "| case | kind | mode | recall | latency_ms | hits |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['case_id']} | {row['kind']} | {row['mode']} | "
            f"{row['recall']:.2f} | {row['latency_ms']} | {','.join(row['hit_runs']) or '—'} |"
        )
    md = args.out / "summary.md"
    md.write_text("\n".join(lines) + "\n")
    print(md.read_text())
    print(f"wrote {out_jsonl} and {md}")


if __name__ == "__main__":
    main()
