"""Campaign catalog: manual run grouping, snapshot lookup/import, FTS5 + optional FAISS."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

from .embeddings import Embedder, embedding_model_name
from .evidence_retrieval import (
    EvidenceRetrievalMode,
    reciprocal_rank_fusion,
    resolve_evidence_retrieval,
)
from .run_meta import load_run_manifest, utc_now
from .sources import SourceError, SourceStore, read_source

# workspace: origins are not auto-indexed as independent campaign evidence.
_WORKSPACE_ORIGIN = re.compile(r"^workspace:", re.IGNORECASE)
PASSAGE_LINES = 40
PASSAGE_OVERLAP = 5
PASSAGE_WARN_CHARS = 8_000
INDEX_VERSION = 1
_log = logging.getLogger(__name__)


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS campaigns (
            campaign_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            out_dir TEXT NOT NULL,
            purpose TEXT,
            outcome TEXT,
            started_at TEXT,
            ended_at TEXT,
            source_count INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS campaign_runs (
            campaign_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            attached_at TEXT NOT NULL,
            PRIMARY KEY (campaign_id, run_id),
            FOREIGN KEY (campaign_id) REFERENCES campaigns(campaign_id),
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        );
        CREATE TABLE IF NOT EXISTS source_occurrences (
            run_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            origin_url TEXT NOT NULL,
            requested_url TEXT,
            final_url TEXT,
            content_sha256 TEXT NOT NULL,
            captured_at TEXT NOT NULL,
            text_path TEXT NOT NULL,
            PRIMARY KEY (run_id, source_id),
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
            campaign_id,
            run_id,
            source_id,
            content,
            start_line UNINDEXED,
            end_line UNINDEXED,
            tokenize = 'porter unicode61'
        );
        """
    )
    conn.commit()


class CampaignCatalog:
    """SQLite registry of campaigns, run membership, and lexical passages."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.db_path = self.root / "catalog.sqlite"
        self._conn = _connect(self.db_path)
        _init_schema(self._conn)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> CampaignCatalog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def create_campaign(self, campaign_id: str) -> None:
        cid = campaign_id.strip()
        if not cid:
            raise ValueError("campaign_id is required")
        self._conn.execute(
            "INSERT OR IGNORE INTO campaigns(campaign_id, created_at) VALUES (?, ?)",
            (cid, utc_now()),
        )
        self._conn.commit()

    def register_run(
        self,
        *,
        run_id: str,
        out_dir: Path,
        purpose: str | None = None,
        outcome: str | None = None,
        started_at: str | None = None,
        ended_at: str | None = None,
        source_count: int = 0,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO runs(run_id, out_dir, purpose, outcome, started_at, ended_at, source_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
              out_dir=excluded.out_dir,
              purpose=excluded.purpose,
              outcome=excluded.outcome,
              started_at=excluded.started_at,
              ended_at=excluded.ended_at,
              source_count=excluded.source_count
            """,
            (
                run_id,
                str(Path(out_dir).resolve()),
                purpose,
                outcome,
                started_at,
                ended_at,
                source_count,
            ),
        )
        self._conn.commit()

    def attach_run(self, campaign_id: str, run_id: str) -> None:
        """Attach a finished run and index its eligible sources into this campaign."""
        self.create_campaign(campaign_id)
        row = self._conn.execute(
            "SELECT out_dir FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise SourceError(f"unknown run_id {run_id!r}; register_run first")
        self._conn.execute(
            """
            INSERT OR IGNORE INTO campaign_runs(campaign_id, run_id, attached_at)
            VALUES (?, ?, ?)
            """,
            (campaign_id, run_id, utc_now()),
        )
        self._conn.commit()
        self._index_run_sources(campaign_id, run_id, Path(row["out_dir"]))

    def _eligible(self, record: dict[str, Any]) -> bool:
        kind = record.get("kind")
        url = str(record.get("url") or "")
        if kind == "read_file" and _WORKSPACE_ORIGIN.match(url):
            return False
        return kind in {"web_fetch", "read_file"}

    def _index_run_sources(self, campaign_id: str, run_id: str, out_dir: Path) -> None:
        index_path = out_dir / "sources" / "index.jsonl"
        if not index_path.is_file():
            return
        # Drop previous FTS rows for this campaign+run so re-attach is idempotent.
        self._conn.execute(
            "DELETE FROM passages WHERE campaign_id = ? AND run_id = ?",
            (campaign_id, run_id),
        )
        for line in index_path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if not self._eligible(record):
                continue
            source_id = record["source_id"]
            sha = record["sha256"]
            text_path = out_dir / "sources" / f"{sha}.txt"
            try:
                text = read_source(out_dir / "sources", sha)
            except (OSError, SourceError):
                continue
            captured = str(record.get("fetched_at") or "")
            self._conn.execute(
                """
                INSERT INTO source_occurrences(
                  run_id, source_id, kind, origin_url, requested_url, final_url,
                  content_sha256, captured_at, text_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, source_id) DO UPDATE SET
                  kind=excluded.kind,
                  origin_url=excluded.origin_url,
                  requested_url=excluded.requested_url,
                  final_url=excluded.final_url,
                  content_sha256=excluded.content_sha256,
                  captured_at=excluded.captured_at,
                  text_path=excluded.text_path
                """,
                (
                    run_id,
                    source_id,
                    record.get("kind") or "web_fetch",
                    record.get("url") or "",
                    record.get("requested_url") or "",
                    record.get("final_url") or "",
                    sha,
                    captured,
                    str(text_path.resolve()),
                ),
            )
            self._index_passages(campaign_id, run_id, source_id, text)
        self._conn.commit()

    def _index_passages(
        self, campaign_id: str, run_id: str, source_id: str, text: str
    ) -> None:
        lines = text.splitlines() or [text]
        step = max(1, PASSAGE_LINES - PASSAGE_OVERLAP)
        start = 0
        while start < len(lines):
            end = min(len(lines), start + PASSAGE_LINES)
            chunk = "\n".join(lines[start:end])
            self._conn.execute(
                """
                INSERT INTO passages(campaign_id, run_id, source_id, content, start_line, end_line)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (campaign_id, run_id, source_id, chunk, start + 1, end),
            )
            if end >= len(lines):
                break
            start += step

    def get_snapshot(
        self, campaign_id: str, run_id: str, source_id: str
    ) -> dict[str, Any]:
        """Load a hash-verified snapshot scoped to the campaign."""
        membership = self._conn.execute(
            """
            SELECT 1 FROM campaign_runs
            WHERE campaign_id = ? AND run_id = ?
            """,
            (campaign_id, run_id),
        ).fetchone()
        if membership is None:
            raise SourceError(
                f"run {run_id!r} is not attached to campaign {campaign_id!r}"
            )
        row = self._conn.execute(
            """
            SELECT * FROM source_occurrences
            WHERE run_id = ? AND source_id = ?
            """,
            (run_id, source_id),
        ).fetchone()
        if row is None:
            raise SourceError(f"unknown snapshot {(run_id, source_id)!r}")
        text_path = Path(row["text_path"])
        data = text_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["content_sha256"]:
            raise SourceError("stored source does not match content_sha256")
        return {
            "run_id": run_id,
            "source_id": source_id,
            "kind": row["kind"],
            "url": row["origin_url"],
            "requested_url": row["requested_url"],
            "final_url": row["final_url"],
            "content_sha256": row["content_sha256"],
            "captured_at": row["captured_at"],
            "text": data.decode(),
        }

    def import_snapshot(
        self,
        campaign_id: str,
        run_id: str,
        source_id: str,
        active_store: SourceStore,
    ) -> dict[str, Any]:
        snap = self.get_snapshot(campaign_id, run_id, source_id)
        return active_store.import_snapshot(snap)

    def search_passages(
        self,
        campaign_id: str,
        query: str,
        *,
        top_k: int = 5,
        exclude_run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Lexical FTS5 search over prior-run passages in the campaign.

        Tokens are OR-joined so partial overlap still matches; BM25 ranks
        multi-term hits first. Over-fetch then dedupe so ``top_k`` is distinct
        sources, not overlapping windows of the same document.
        """
        q = (query or "").strip()
        if not q:
            return []
        tokens = re.findall(r"[A-Za-z0-9_./+-]+", q)
        if not tokens:
            return []
        # OR + BM25: prefer passages that hit more query terms without requiring all.
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:12])
        want = max(1, top_k)
        fetch_limit = min(80, max(want * 8, 40))
        params: list[Any] = [campaign_id, fts_query]
        sql = """
            SELECT passages.run_id AS run_id,
                   passages.source_id AS source_id,
                   passages.content AS content,
                   passages.start_line AS start_line,
                   passages.end_line AS end_line,
                   o.origin_url AS origin_url,
                   o.captured_at AS captured_at,
                   o.content_sha256 AS content_sha256,
                   o.kind AS kind,
                   o.requested_url AS requested_url,
                   o.final_url AS final_url,
                   o.text_path AS text_path,
                   bm25(passages) AS rank
            FROM passages
            JOIN source_occurrences o
              ON o.run_id = passages.run_id AND o.source_id = passages.source_id
            WHERE passages.campaign_id = ? AND passages MATCH ?
        """
        if exclude_run_id:
            sql += " AND passages.run_id != ?"
            params.append(exclude_run_id)
        sql += " ORDER BY rank LIMIT ?"
        params.append(fetch_limit)
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        results = []
        seen: set[tuple[str, str]] = set()
        for row in rows:
            key = (row["run_id"], row["source_id"])
            if key in seen:
                continue
            seen.add(key)
            results.append(
                {
                    "original_run_id": row["run_id"],
                    "original_source_id": row["source_id"],
                    "content": row["content"],
                    "start_line": row["start_line"],
                    "end_line": row["end_line"],
                    "url": row["origin_url"],
                    "captured_at": row["captured_at"],
                    "content_sha256": row["content_sha256"],
                    "kind": row["kind"],
                    "requested_url": row["requested_url"],
                    "final_url": row["final_url"],
                    "text_path": row["text_path"],
                }
            )
            if len(results) >= want:
                break
        return results

    def sync_run_from_out_dir(self, out_dir: Path) -> str | None:
        """Upsert run row from ``run.json`` if present; return run_id."""
        meta = load_run_manifest(out_dir)
        if not meta or not meta.get("run_id"):
            return None
        self.register_run(
            run_id=str(meta["run_id"]),
            out_dir=out_dir,
            purpose=meta.get("purpose"),
            outcome=meta.get("outcome"),
            started_at=meta.get("started_at"),
            ended_at=meta.get("ended_at"),
            source_count=int(meta.get("source_count") or 0),
        )
        return str(meta["run_id"])

    def _indexes_dir(self) -> Path:
        path = self.root / "indexes"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _faiss_path(self, campaign_id: str) -> Path:
        return self._indexes_dir() / f"{campaign_id}.faiss"

    def _manifest_path(self, campaign_id: str) -> Path:
        return self._indexes_dir() / f"{campaign_id}.manifest.json"

    def list_campaign_passages(self, campaign_id: str) -> list[dict[str, Any]]:
        """All FTS passage rows for a campaign joined to occurrence metadata."""
        rows = self._conn.execute(
            """
            SELECT passages.run_id AS run_id,
                   passages.source_id AS source_id,
                   passages.content AS content,
                   passages.start_line AS start_line,
                   passages.end_line AS end_line,
                   o.origin_url AS origin_url,
                   o.captured_at AS captured_at,
                   o.content_sha256 AS content_sha256,
                   o.kind AS kind,
                   o.requested_url AS requested_url,
                   o.final_url AS final_url,
                   o.text_path AS text_path
            FROM passages
            JOIN source_occurrences o
              ON o.run_id = passages.run_id AND o.source_id = passages.source_id
            WHERE passages.campaign_id = ?
            ORDER BY passages.run_id, passages.source_id, passages.start_line
            """,
            (campaign_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_indexed_source_inventory(
        self,
        campaign_id: str,
        *,
        max_rows: int = 20,
        exclude_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Compact title inventory of distinct indexed source occurrences.

        Reads optional ``title`` from each run's ``sources/index.jsonl`` via
        host-known out_dir paths. Falls back to URL/origin labels. No passage
        bodies. Returns ``{rows, shown, total, text}``.
        """
        cid = campaign_id.strip()
        max_rows = max(1, min(int(max_rows), 50))
        rows = self._conn.execute(
            """
            SELECT DISTINCT o.run_id AS run_id,
                            o.source_id AS source_id,
                            o.origin_url AS origin_url,
                            o.content_sha256 AS content_sha256,
                            r.out_dir AS out_dir
            FROM source_occurrences o
            JOIN passages p
              ON p.run_id = o.run_id AND p.source_id = o.source_id
            JOIN runs r ON r.run_id = o.run_id
            WHERE p.campaign_id = ?
            ORDER BY o.run_id, o.source_id
            """,
            (cid,),
        ).fetchall()
        title_cache: dict[tuple[str, str], str] = {}
        entries: list[dict[str, str]] = []
        seen_keys: set[str] = set()
        for row in rows:
            run_id = str(row["run_id"])
            if exclude_run_id and run_id == exclude_run_id:
                continue
            source_id = str(row["source_id"])
            origin = str(row["origin_url"] or "")
            sha = str(row["content_sha256"] or "")
            dedupe = f"{run_id}\0{sha or origin}"
            if dedupe in seen_keys:
                continue
            seen_keys.add(dedupe)
            title = title_cache.get((run_id, source_id), "")
            if not title:
                title = self._title_from_run_index(
                    Path(row["out_dir"]), source_id, fallback=origin or source_id
                )
                title_cache[(run_id, source_id)] = title
            entries.append(
                {
                    "run_id": run_id,
                    "source_id": source_id,
                    "title": title,
                    "url": origin,
                }
            )
        total = len(entries)
        shown = entries[:max_rows]
        lines = ["Searchable historical library (use search_evidence; not citable as-is):"]
        by_run: dict[str, list[dict[str, str]]] = {}
        for item in shown:
            by_run.setdefault(item["run_id"], []).append(item)
        if not shown:
            lines.append("  (empty)")
        else:
            for run_id, items in by_run.items():
                lines.append(f"  {run_id}:")
                for item in items:
                    lines.append(f"    - {item['title']}")
            if total > len(shown):
                lines.append(f"  Showing {len(shown)} of {total} indexed source occurrences.")
            else:
                lines.append(f"  Showing {len(shown)} of {total} indexed source occurrences.")
        text = "\n".join(lines)
        if len(text) > 2000:
            text = text[:1999].rstrip() + "…"
        return {"rows": shown, "shown": len(shown), "total": total, "text": text}

    def _title_from_run_index(self, out_dir: Path, source_id: str, *, fallback: str) -> str:
        index_path = Path(out_dir) / "sources" / "index.jsonl"
        if not index_path.is_file():
            return fallback
        try:
            for line in index_path.read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if str(record.get("source_id") or "") != source_id:
                    continue
                title = record.get("title")
                if isinstance(title, str) and title.strip():
                    return title.strip()
                return str(record.get("url") or fallback)
        except (OSError, json.JSONDecodeError):
            return fallback
        return fallback

    def rebuild_semantic_index(
        self,
        campaign_id: str,
        embedder: Embedder,
        *,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Full FAISS rebuild for one campaign (explicit; not called from attach_run)."""
        cid = campaign_id.strip()
        if not cid:
            raise ValueError("campaign_id is required")
        passages = self.list_campaign_passages(cid)
        model = model_name or embedding_model_name()
        if not passages:
            # Empty but consistent index artifacts.
            manifest = {
                "campaign_id": cid,
                "model_name": model,
                "index_version": INDEX_VERSION,
                "ntotal": 0,
                "passages": [],
            }
            self._manifest_path(cid).write_text(json.dumps(manifest, indent=2) + "\n")
            self._write_faiss(cid, [], dim=8)
            return manifest

        texts = [str(p["content"]) for p in passages]
        for text in texts:
            if len(text) > PASSAGE_WARN_CHARS:
                _log.warning(
                    "campaign %s passage length %s exceeds %s chars; embedding may truncate",
                    cid,
                    len(text),
                    PASSAGE_WARN_CHARS,
                )
        vectors = embedder.embed(texts)
        if len(vectors) != len(passages):
            raise SourceError("embedder returned the wrong number of passage vectors")
        dim = len(vectors[0]) if vectors else 8
        entries = []
        for faiss_id, (passage, vector) in enumerate(zip(passages, vectors, strict=True)):
            if len(vector) != dim:
                raise SourceError("inconsistent embedding dimensions")
            entries.append(
                {
                    "faiss_id": faiss_id,
                    "run_id": passage["run_id"],
                    "source_id": passage["source_id"],
                    "start_line": int(passage["start_line"]),
                    "end_line": int(passage["end_line"]),
                    "content_sha256": passage["content_sha256"],
                }
            )
        self._write_faiss(cid, vectors, dim=dim)
        manifest = {
            "campaign_id": cid,
            "model_name": model,
            "index_version": INDEX_VERSION,
            "ntotal": len(entries),
            "dim": dim,
            "passages": entries,
        }
        self._manifest_path(cid).write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest

    def _write_faiss(self, campaign_id: str, vectors: list[list[float]], *, dim: int) -> None:
        import numpy as np

        try:
            import faiss
        except ImportError as exc:
            raise SourceError(
                "faiss-cpu is required for semantic campaign indexes; "
                "install with: pip install 'search-agent[embeddings]'"
            ) from exc
        index = faiss.IndexFlatIP(dim)
        if vectors:
            mat = np.asarray(vectors, dtype=np.float32)
            # Assume caller already L2-normalized (SentenceTransformer / tests).
            index.add(mat)
        faiss.write_index(index, str(self._faiss_path(campaign_id)))

    def load_semantic_index(self, campaign_id: str) -> tuple[Any, dict[str, Any]]:
        """Load FAISS + manifest; reject inconsistent pairs."""
        faiss_path = self._faiss_path(campaign_id)
        manifest_path = self._manifest_path(campaign_id)
        if not faiss_path.is_file() or not manifest_path.is_file():
            raise SourceError(f"no semantic index for campaign {campaign_id!r}; rebuild first")
        try:
            import faiss
        except ImportError as exc:
            raise SourceError(
                "faiss-cpu is required for semantic campaign indexes; "
                "install with: pip install 'search-agent[embeddings]'"
            ) from exc
        manifest = json.loads(manifest_path.read_text())
        index = faiss.read_index(str(faiss_path))
        ntotal = int(manifest.get("ntotal") or 0)
        if index.ntotal != ntotal:
            raise SourceError(
                f"semantic index mismatch for {campaign_id!r}: "
                f"faiss ntotal={index.ntotal} manifest ntotal={ntotal}"
            )
        if int(manifest.get("index_version") or 0) != INDEX_VERSION:
            raise SourceError(
                f"semantic index version mismatch for {campaign_id!r}; rebuild required"
            )
        if manifest.get("campaign_id") != campaign_id:
            raise SourceError("semantic manifest campaign_id does not match load request")
        return index, manifest

    def _resolve_manifest_hit(self, campaign_id: str, entry: dict[str, Any]) -> dict[str, Any] | None:
        """Join a FAISS manifest entry to live passage + occurrence rows."""
        row = self._conn.execute(
            """
            SELECT passages.content AS content,
                   o.origin_url AS origin_url,
                   o.captured_at AS captured_at,
                   o.content_sha256 AS content_sha256,
                   o.kind AS kind,
                   o.requested_url AS requested_url,
                   o.final_url AS final_url,
                   o.text_path AS text_path
            FROM passages
            JOIN source_occurrences o
              ON o.run_id = passages.run_id AND o.source_id = passages.source_id
            WHERE passages.campaign_id = ?
              AND passages.run_id = ?
              AND passages.source_id = ?
              AND passages.start_line = ?
              AND passages.end_line = ?
            """,
            (
                campaign_id,
                entry["run_id"],
                entry["source_id"],
                int(entry["start_line"]),
                int(entry["end_line"]),
            ),
        ).fetchone()
        if row is None:
            return None
        if row["content_sha256"] != entry.get("content_sha256"):
            return None
        return {
            "original_run_id": entry["run_id"],
            "original_source_id": entry["source_id"],
            "content": row["content"],
            "start_line": int(entry["start_line"]),
            "end_line": int(entry["end_line"]),
            "url": row["origin_url"],
            "captured_at": row["captured_at"],
            "content_sha256": row["content_sha256"],
            "kind": row["kind"],
            "requested_url": row["requested_url"],
            "final_url": row["final_url"],
            "text_path": row["text_path"],
        }

    def search_semantic(
        self,
        campaign_id: str,
        query: str,
        *,
        embedder: Embedder,
        top_k: int = 5,
        exclude_run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """FAISS-only passage search; returns same hit shape as search_passages."""
        q = (query or "").strip()
        if not q:
            return []
        index, manifest = self.load_semantic_index(campaign_id)
        if index.ntotal == 0:
            return []
        vectors = embedder.embed([q])
        if not vectors or not vectors[0]:
            return []
        import numpy as np

        want = max(1, top_k)
        # Over-fetch then filter exclude_run / dedupe sources.
        pool = min(index.ntotal, max(want * 8, 40))
        query_vec = np.asarray([vectors[0]], dtype=np.float32)
        _scores, positions = index.search(query_vec, pool)
        by_id = {int(p["faiss_id"]): p for p in manifest.get("passages") or []}
        results: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for faiss_id in positions[0].tolist():
            if faiss_id < 0:
                continue
            entry = by_id.get(int(faiss_id))
            if entry is None:
                continue
            if exclude_run_id and entry["run_id"] == exclude_run_id:
                continue
            key = (entry["run_id"], entry["source_id"])
            if key in seen:
                continue
            hit = self._resolve_manifest_hit(campaign_id, entry)
            if hit is None:
                continue
            seen.add(key)
            results.append(hit)
            if len(results) >= want:
                break
        return results

    @staticmethod
    def _passage_key(hit: dict[str, Any]) -> str:
        return (
            f"{hit['original_run_id']}\0{hit['original_source_id']}\0"
            f"{hit.get('start_line')}\0{hit.get('end_line')}"
        )

    def search_evidence(
        self,
        campaign_id: str,
        query: str,
        *,
        top_k: int = 5,
        exclude_run_id: str | None = None,
        mode: EvidenceRetrievalMode | str | None = None,
        embedder: Embedder | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """Dispatch lexical / semantic / hybrid. Returns (hits, mode_used)."""
        resolved = resolve_evidence_retrieval(None if mode is None else str(mode))
        want = max(1, top_k)
        note_mode = resolved

        def lexical() -> list[dict[str, Any]]:
            return self.search_passages(
                campaign_id, query, top_k=want, exclude_run_id=exclude_run_id
            )

        def semantic() -> list[dict[str, Any]]:
            if embedder is None:
                raise SourceError("semantic retrieval requires an embedder")
            return self.search_semantic(
                campaign_id,
                query,
                embedder=embedder,
                top_k=want,
                exclude_run_id=exclude_run_id,
            )

        if resolved == "lexical":
            return lexical(), note_mode

        if resolved == "semantic":
            try:
                return semantic(), note_mode
            except Exception:
                return lexical(), "lexical"

        # hybrid
        lex_hits: list[dict[str, Any]] = []
        sem_hits: list[dict[str, Any]] = []
        try:
            lex_hits = self.search_passages(
                campaign_id, query, top_k=want, exclude_run_id=exclude_run_id
            )
        except Exception:
            lex_hits = []
        try:
            if embedder is not None:
                sem_hits = self.search_semantic(
                    campaign_id,
                    query,
                    embedder=embedder,
                    top_k=want,
                    exclude_run_id=exclude_run_id,
                )
        except Exception:
            sem_hits = []

        if not sem_hits and not lex_hits:
            return [], "lexical" if embedder is None else note_mode
        if not sem_hits:
            return lex_hits, "lexical"
        if not lex_hits:
            return sem_hits, "semantic"

        by_key = {self._passage_key(h): h for h in lex_hits}
        by_key.update({self._passage_key(h): h for h in sem_hits})
        ranking_ids = reciprocal_rank_fusion(
            [
                [self._passage_key(h) for h in lex_hits],
                [self._passage_key(h) for h in sem_hits],
            ]
        )
        # Distinct sources, preserving RRF order (first passage per source wins).
        results: list[dict[str, Any]] = []
        seen_sources: set[tuple[str, str]] = set()
        for key in ranking_ids:
            hit = by_key.get(key)
            if hit is None:
                continue
            src = (hit["original_run_id"], hit["original_source_id"])
            if src in seen_sources:
                continue
            seen_sources.add(src)
            results.append(hit)
            if len(results) >= want:
                break
        return results, note_mode


def numbered_passage(text: str, start_line: int = 1) -> str:
    """Format text with absolute line numbers for tool responses."""
    lines = text.splitlines() or [text]
    return "\n".join(f"{start_line + i}| {line}" for i, line in enumerate(lines))
