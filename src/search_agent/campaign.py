"""Campaign catalog: manual run grouping, snapshot lookup/import, FTS5 + optional FAISS."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .embeddings import Embedder, embedding_model_name
from .evidence_retrieval import (
    EvidenceRetrievalMode,
    reciprocal_rank_fusion,
    resolve_evidence_retrieval,
)
from .probes import (
    EXECUTION_ID_RE,
    ExecutionError,
    load_execution_index,
    read_execution_snapshot,
)
from .run_meta import load_run_manifest, utc_now
from .sources import (
    SourceError,
    SourceStore,
    is_blocked,
    is_blocked_record,
    normalize_blocked,
    read_source,
)

# workspace: origins are not auto-indexed as independent campaign evidence.
_WORKSPACE_ORIGIN = re.compile(r"^workspace:", re.IGNORECASE)
_SOURCE_ID_RE = re.compile(r"^src_\d{6}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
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


_CAMPAIGN_OUTCOME_COLUMNS = {
    "status": "TEXT NOT NULL DEFAULT 'incomplete'",
    "summary_json": "TEXT NOT NULL DEFAULT '{}'",
    "summary_sha256": "TEXT NOT NULL DEFAULT ''",
}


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
        CREATE TABLE IF NOT EXISTS execution_records (
            run_id TEXT NOT NULL,
            execution_id TEXT NOT NULL,
            tool_call_id TEXT,
            command TEXT NOT NULL,
            workdir TEXT,
            status TEXT NOT NULL,
            exit_code INTEGER,
            timed_out INTEGER DEFAULT 0,
            infra_error TEXT,
            started_at TEXT,
            duration_ms INTEGER DEFAULT 0,
            sandbox_env_json TEXT,
            snapshot_sha256 TEXT NOT NULL,
            snapshot_path TEXT NOT NULL,
            total_bytes INTEGER DEFAULT 0,
            retained_bytes INTEGER DEFAULT 0,
            omitted_bytes INTEGER DEFAULT 0,
            capture_truncated INTEGER DEFAULT 0,
            preview_truncated INTEGER DEFAULT 0,
            segment_count INTEGER DEFAULT 0,
            output_preview TEXT,
            PRIMARY KEY (run_id, execution_id),
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        );
        CREATE TABLE IF NOT EXISTS campaign_outcomes (
            campaign_id TEXT PRIMARY KEY,
            brief_sha256 TEXT NOT NULL,
            output_path TEXT NOT NULL,
            output_sha256 TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'incomplete',
            materials_json TEXT NOT NULL,
            summary_json TEXT NOT NULL DEFAULT '{}',
            summary_sha256 TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS campaign_outcomes_brief
            ON campaign_outcomes(brief_sha256);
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
    # Catalogs created before campaign summaries lack these columns; add them in place.
    existing = {row[1] for row in conn.execute("PRAGMA table_info(campaign_outcomes)")}
    for column, definition in _CAMPAIGN_OUTCOME_COLUMNS.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE campaign_outcomes ADD COLUMN {column} {definition}")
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
        out_dir = Path(row["out_dir"])
        self._index_run_sources(campaign_id, run_id, out_dir)
        self._index_run_executions(campaign_id, run_id, out_dir)

    def _index_run_executions(self, _campaign_id: str, run_id: str, out_dir: Path) -> None:
        """Register host execution records from ``executions/index.jsonl`` (never FTS/FAISS)."""
        exec_root = (out_dir / "executions").resolve()
        index_path = exec_root / "index.jsonl"
        if not index_path.is_file():
            return
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            eid = str(rec.get("execution_id") or "")
            sha = str(rec.get("snapshot_sha256") or "").strip().lower()
            if not EXECUTION_ID_RE.fullmatch(eid) or not _SHA256_RE.fullmatch(sha):
                continue
            snap_path = (exec_root / f"{sha}.json").resolve()
            if not snap_path.is_relative_to(exec_root) or not snap_path.is_file():
                continue
            self._conn.execute(
                """
                INSERT INTO execution_records(
                  run_id, execution_id, tool_call_id, command, workdir, status,
                  exit_code, timed_out, infra_error, started_at, duration_ms,
                  sandbox_env_json, snapshot_sha256, snapshot_path, total_bytes,
                  retained_bytes, omitted_bytes, capture_truncated,
                  preview_truncated, segment_count, output_preview
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, execution_id) DO UPDATE SET
                  tool_call_id=excluded.tool_call_id,
                  command=excluded.command,
                  workdir=excluded.workdir,
                  status=excluded.status,
                  exit_code=excluded.exit_code,
                  timed_out=excluded.timed_out,
                  infra_error=excluded.infra_error,
                  started_at=excluded.started_at,
                  duration_ms=excluded.duration_ms,
                  sandbox_env_json=excluded.sandbox_env_json,
                  snapshot_sha256=excluded.snapshot_sha256,
                  snapshot_path=excluded.snapshot_path,
                  total_bytes=excluded.total_bytes,
                  retained_bytes=excluded.retained_bytes,
                  omitted_bytes=excluded.omitted_bytes,
                  capture_truncated=excluded.capture_truncated,
                  preview_truncated=excluded.preview_truncated,
                  segment_count=excluded.segment_count,
                  output_preview=excluded.output_preview
                """,
                (
                    run_id,
                    eid,
                    str(rec.get("tool_call_id") or ""),
                    str(rec.get("command") or ""),
                    str(rec.get("workdir") or "/work"),
                    str(rec.get("status") or "infra_error"),
                    rec.get("exit_code"),
                    1 if rec.get("timed_out") else 0,
                    rec.get("infra_error"),
                    str(rec.get("started_at") or ""),
                    int(rec.get("duration_ms") or 0),
                    json.dumps(rec.get("sandbox_env") or {}, ensure_ascii=False),
                    sha,
                    str(snap_path),
                    int(rec.get("total_bytes") or 0),
                    int(rec.get("retained_bytes") or 0),
                    int(rec.get("omitted_bytes") or 0),
                    1 if rec.get("capture_truncated") else 0,
                    1 if rec.get("preview_truncated") else 0,
                    int(rec.get("segment_count") or 0),
                    str(rec.get("output_preview") or ""),
                ),
            )
        self._conn.commit()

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
        blocked: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Compact title inventory of distinct indexed source occurrences.

        Reads optional ``title`` from each run's ``sources/index.jsonl`` via
        host-known out_dir paths. Falls back to URL/origin labels. No passage
        bodies. Returns ``{rows, shown, total, text}``.
        """
        cid = campaign_id.strip()
        max_rows = max(1, min(int(max_rows), 50))
        parts = normalize_blocked(blocked)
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
            # Withheld rows are not listed or counted: their locator or title is restricted.
            if parts and (
                is_blocked_record({"origin_url": origin}, parts) or is_blocked(title, parts)
            ):
                continue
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
        blocked: Sequence[str] = (),
    ) -> tuple[list[dict[str, Any]], str]:
        """Dispatch lexical / semantic / hybrid. Returns (hits, mode_used).

        ``blocked`` removes hits whose origin, requested or final locator matches a source
        restriction. Screening runs after retrieval, so fewer than ``top_k`` hits may return.
        """
        hits, mode_used = self._dispatch_evidence(
            campaign_id, query, top_k=top_k, exclude_run_id=exclude_run_id,
            mode=mode, embedder=embedder,
        )
        parts = normalize_blocked(blocked)
        if parts:
            hits = [hit for hit in hits if not is_blocked_record(hit, parts)]
        return hits, mode_used

    def _dispatch_evidence(
        self,
        campaign_id: str,
        query: str,
        *,
        top_k: int = 5,
        exclude_run_id: str | None = None,
        mode: EvidenceRetrievalMode | str | None = None,
        embedder: Embedder | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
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

    def _assert_campaign_run(self, campaign_id: str, run_id: str) -> Path:
        """Verify run_id is attached to campaign_id and return its host out_dir."""
        row = self._conn.execute(
            """
            SELECT r.out_dir AS out_dir
            FROM campaign_runs cr
            JOIN runs r ON r.run_id = cr.run_id
            WHERE cr.campaign_id = ? AND cr.run_id = ?
            """,
            (campaign_id, run_id),
        ).fetchone()
        if row is None:
            raise SourceError(
                f"run {run_id!r} is not attached to campaign {campaign_id!r}"
            )
        return Path(row["out_dir"])

    def resolve_execution_for_campaign(
        self, campaign_id: str, run_id: str, execution_id: str
    ) -> tuple[dict[str, Any] | None, Path | None, str | None]:
        """Resolve an authorized campaign execution record and executions root."""
        eid = str(execution_id or "").strip()
        if not EXECUTION_ID_RE.fullmatch(eid):
            return None, None, f"invalid execution_id format {execution_id!r}"
        try:
            out_dir = self._assert_campaign_run(campaign_id, run_id)
        except SourceError as exc:
            return None, None, str(exc)
        exec_root = (out_dir / "executions").resolve()
        row = self._conn.execute(
            """
            SELECT * FROM execution_records
            WHERE run_id = ? AND execution_id = ?
            """,
            (run_id, eid),
        ).fetchone()
        if row is not None:
            try:
                sandbox_env = json.loads(row["sandbox_env_json"] or "{}")
            except json.JSONDecodeError:
                sandbox_env = {}
            record = {
                "run_id": row["run_id"],
                "execution_id": row["execution_id"],
                "tool_call_id": row["tool_call_id"] or "",
                "command": row["command"],
                "workdir": row["workdir"] or "/work",
                "status": row["status"],
                "exit_code": row["exit_code"],
                "timed_out": bool(row["timed_out"]),
                "infra_error": row["infra_error"],
                "started_at": row["started_at"] or "",
                "duration_ms": int(row["duration_ms"] or 0),
                "sandbox_env": sandbox_env,
                "snapshot_sha256": row["snapshot_sha256"],
                "total_bytes": int(row["total_bytes"] or 0),
                "retained_bytes": int(row["retained_bytes"] or 0),
                "omitted_bytes": int(row["omitted_bytes"] or 0),
                "capture_truncated": bool(row["capture_truncated"]),
                "preview_truncated": bool(row["preview_truncated"]),
                "segment_count": int(row["segment_count"] or 0),
                "output_preview": row["output_preview"] or "",
            }
            return record, exec_root, None
        # Fallback to authorized run-local executions/index.jsonl if present.
        local = load_execution_index(out_dir)
        rec = local.get(eid)
        if rec is None:
            return None, None, f"execution_id {eid!r} not found in run {run_id!r}"
        return rec, exec_root, None

    def get_execution_record(
        self,
        campaign_id: str,
        run_id: str,
        execution_id: str,
        *,
        segment_index: int = 0,
        offset: int = 0,
        max_chars: int = 12_000,
        blocked: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Exact bounded lookup of a recorded Bash execution scoped to a campaign."""
        record, exec_root, err = self.resolve_execution_for_campaign(
            campaign_id, run_id, execution_id
        )
        if err or record is None or exec_root is None:
            raise ExecutionError(err or f"unknown execution {(run_id, execution_id)!r}")
        parts = normalize_blocked(blocked)
        if parts and is_blocked(str(record.get("command") or ""), parts):
            raise SourceError("this execution names a source that is blocked for this run")
        snapshot = read_execution_snapshot(exec_root, str(record.get("snapshot_sha256") or ""))
        segments: list[str] = snapshot["segments"]
        total_segments = len(segments)
        seg_idx = max(0, int(segment_index))
        off = max(0, int(offset))
        limit = max(1, min(int(max_chars), 24_000))
        if total_segments == 0:
            chunk = ""
            seg_chars = 0
            next_offset = None
        elif seg_idx >= total_segments:
            raise ExecutionError(
                f"segment_index {seg_idx} out of range (total_segments={total_segments})"
            )
        else:
            seg = segments[seg_idx]
            seg_chars = len(seg)
            chunk = seg[off : off + limit]
            next_offset = off + len(chunk) if off + len(chunk) < seg_chars else None
        return {
            "record_type": "execution",
            "run_id": run_id,
            "execution_id": record["execution_id"],
            "tool_call_id": record.get("tool_call_id") or "",
            "command": record.get("command") or "",
            "workdir": record.get("workdir") or "/work",
            "status": record.get("status") or "",
            "exit_code": record.get("exit_code"),
            "timed_out": bool(record.get("timed_out", False)),
            "infra_error": record.get("infra_error"),
            "started_at": record.get("started_at") or "",
            "duration_ms": int(record.get("duration_ms") or 0),
            "sandbox_env": dict(record.get("sandbox_env") or {}),
            "snapshot_sha256": record.get("snapshot_sha256") or "",
            "capture_truncated": bool(snapshot.get("capture_truncated", False)),
            "total_bytes": int(snapshot.get("total_bytes") or 0),
            "omitted_bytes": int(snapshot.get("omitted_bytes") or 0),
            "segment_index": seg_idx,
            "total_segments": total_segments,
            "segment_chars": seg_chars,
            "offset": off,
            "next_offset": next_offset,
            "output": chunk,
        }

    def get_source_record(
        self,
        campaign_id: str,
        run_id: str,
        source_id: str,
        *,
        offset: int = 1,
        max_chars: int = 12_000,
        blocked: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Exact bounded lookup of a registered source (indexed or run-local)."""
        sid = str(source_id or "").strip()
        if not _SOURCE_ID_RE.fullmatch(sid):
            raise SourceError(f"invalid source_id format {source_id!r}")
        out_dir = self._assert_campaign_run(campaign_id, run_id)
        try:
            snap = self.get_snapshot(campaign_id, run_id, sid)
            text = str(snap["text"])
            meta = {
                "kind": snap["kind"],
                "url": snap["url"],
                "captured_at": snap["captured_at"],
                "content_sha256": snap["content_sha256"],
                "title": self._title_from_run_index(out_dir, sid, fallback=snap["url"]),
            }
        except SourceError:
            # Fallback: authorized run-local sources/index.jsonl (e.g. workspace: file).
            index_path = out_dir / "sources" / "index.jsonl"
            if not index_path.is_file():
                raise SourceError(
                    f"source_id {sid!r} not found in run {run_id!r}"
                ) from None
            found: dict[str, Any] | None = None
            for line in index_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if str(rec.get("source_id") or "") == sid:
                    found = rec
                    break
            if found is None:
                raise SourceError(
                    f"source_id {sid!r} not found in run {run_id!r}"
                ) from None
            sha = str(found.get("sha256") or "")
            text = read_source(out_dir / "sources", sha)
            meta = {
                "kind": str(found.get("kind") or "web_fetch"),
                "url": str(found.get("url") or ""),
                "captured_at": str(found.get("fetched_at") or ""),
                "content_sha256": sha,
                "title": str(found.get("title") or found.get("url") or sid),
            }
        parts = normalize_blocked(blocked)
        if parts and is_blocked_record({"url": meta["url"], "title": meta["title"]}, parts):
            raise SourceError("this source is blocked for this run")

        lines = text.splitlines()
        start_idx = max(0, int(offset) - 1)
        limit = max(1, min(int(max_chars), 24_000))
        chosen: list[str] = []
        size = 0
        idx = start_idx
        while idx < len(lines):
            line = lines[idx]
            if chosen and size + len(line) + 1 > limit:
                break
            chosen.append(line)
            size += len(line) + 1
            idx += 1
        next_offset = idx + 1 if idx < len(lines) else None
        return {
            "record_type": "source",
            "run_id": run_id,
            "source_id": sid,
            **meta,
            "start_line": start_idx + 1 if chosen else 0,
            "end_line": idx if chosen else 0,
            "total_lines": len(lines),
            "next_offset": next_offset,
            "content": "\n".join(chosen),
        }

    def get_research_record(
        self,
        campaign_id: str,
        run_id: str,
        record_type: str,
        record_id: str,
        *,
        segment_index: int = 0,
        offset: int | None = None,
        max_chars: int = 12_000,
        blocked: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Campaign-scoped exact record lookup for 'source' or 'execution'."""
        kind = str(record_type or "").strip().lower()
        if kind == "source":
            return self.get_source_record(
                campaign_id,
                run_id,
                record_id,
                offset=1 if offset is None else int(offset),
                max_chars=max_chars,
                blocked=blocked,
            )
        if kind == "execution":
            return self.get_execution_record(
                campaign_id,
                run_id,
                record_id,
                segment_index=segment_index,
                offset=0 if offset is None else int(offset),
                max_chars=max_chars,
                blocked=blocked,
            )
        if kind == "artifact":
            raise SourceError("record_type='artifact' is not available prior to V5D")
        raise SourceError(
            f"unknown record_type {record_type!r}; expected 'source' or 'execution'"
        )

    def list_research_records(
        self,
        campaign_id: str,
        *,
        run_id: str | None = None,
        record_type: str | None = None,
        limit: int = 25,
        offset: int = 0,
        blocked: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Bounded paginated discovery of authorized source and execution IDs.

        Records naming a blocked source are omitted before pagination, so ``total`` counts
        only the records this caller may see.
        """
        parts = normalize_blocked(blocked)
        want_type = str(record_type).strip().lower() if record_type else None
        if want_type not in {None, "source", "execution"}:
            raise SourceError(
                f"unknown record_type {record_type!r}; expected 'source' or 'execution'"
            )
        runs_rows = self._conn.execute(
            """
            SELECT cr.run_id AS run_id, r.out_dir AS out_dir, r.outcome AS outcome
            FROM campaign_runs cr
            JOIN runs r ON r.run_id = cr.run_id
            WHERE cr.campaign_id = ?
            ORDER BY cr.attached_at, cr.run_id
            """,
            (campaign_id,),
        ).fetchall()
        if run_id:
            runs_rows = [r for r in runs_rows if r["run_id"] == run_id]

        entries: list[dict[str, Any]] = []
        for rrow in runs_rows:
            rid = str(rrow["run_id"])
            out_dir = Path(rrow["out_dir"])
            if want_type in {None, "source"}:
                seen_sids: set[str] = set()
                index_path = out_dir / "sources" / "index.jsonl"
                if index_path.is_file():
                    try:
                        for line in index_path.read_text(encoding="utf-8").splitlines():
                            if not line.strip():
                                continue
                            rec = json.loads(line)
                            sid = str(rec.get("source_id") or "")
                            if not sid or sid in seen_sids:
                                continue
                            seen_sids.add(sid)
                            preview = str(rec.get("title") or rec.get("url") or sid)
                            if parts and (
                                is_blocked_record({"url": rec.get("url") or ""}, parts)
                                or is_blocked(preview, parts)
                            ):
                                continue
                            entries.append(
                                {
                                    "run_id": rid,
                                    "record_type": "source",
                                    "record_id": sid,
                                    "kind": str(rec.get("kind") or "web_fetch"),
                                    "url": str(rec.get("url") or ""),
                                    "preview": preview[:160],
                                }
                            )
                    except (OSError, json.JSONDecodeError):
                        pass
            if want_type in {None, "execution"}:
                exec_rows = self._conn.execute(
                    """
                    SELECT execution_id, status, exit_code, command, output_preview,
                           capture_truncated
                    FROM execution_records
                    WHERE run_id = ?
                    ORDER BY execution_id
                    """,
                    (rid,),
                ).fetchall()
                for erow in exec_rows:
                    cmd = " ".join(str(erow["command"] or "").split())
                    if parts and is_blocked(cmd, parts):
                        continue
                    entries.append(
                        {
                            "run_id": rid,
                            "record_type": "execution",
                            "record_id": str(erow["execution_id"]),
                            "status": str(erow["status"]),
                            "exit_code": erow["exit_code"],
                            "capture_truncated": bool(erow["capture_truncated"]),
                            "command_preview": cmd[:160],
                            "output_preview": str(erow["output_preview"] or "")[:160],
                        }
                    )

        total = len(entries)
        off = max(0, int(offset))
        lim = max(1, min(int(limit), 50))
        page = entries[off : off + lim]
        next_offset = off + len(page) if off + len(page) < total else None
        return {
            "records": page,
            "total": total,
            "offset": off,
            "limit": lim,
            "next_offset": next_offset,
        }

    def source_identity(self, campaign_id: str, run_id: str, source_id: str) -> str | None:
        """Origin URL of a source registered under this campaign's attached runs, if any."""
        row = self._conn.execute(
            """
            SELECT o.origin_url AS origin_url
            FROM source_occurrences o
            JOIN campaign_runs cr ON cr.run_id = o.run_id
            WHERE cr.campaign_id = ? AND o.run_id = ? AND o.source_id = ?
            LIMIT 1
            """,
            (campaign_id, run_id, source_id),
        ).fetchone()
        return str(row["origin_url"]) if row else None

    def record_campaign_outcome(
        self,
        *,
        campaign_id: str,
        brief_sha256: str,
        output_path: Path,
        output_sha256: str,
        status: str,
        materials: list[dict[str, Any]],
        summary: dict[str, Any],
    ) -> None:
        """Record one campaign's same-brief summary, ready or nonready.

        ``status`` is ``ready`` only for a verified, accepted campaign; ``materials`` holds
        selected primary materials only for ``ready``. The saved output's digest is stored with
        the summary; history readers re-hash the saved file before trusting anything here.
        """
        summary_json = json.dumps(summary, ensure_ascii=False, sort_keys=True)
        self._conn.execute(
            """
            INSERT INTO campaign_outcomes(
                campaign_id, brief_sha256, output_path, output_sha256, recorded_at,
                status, materials_json, summary_json, summary_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(campaign_id) DO UPDATE SET
              brief_sha256=excluded.brief_sha256,
              output_path=excluded.output_path,
              output_sha256=excluded.output_sha256,
              recorded_at=excluded.recorded_at,
              status=excluded.status,
              materials_json=excluded.materials_json,
              summary_json=excluded.summary_json,
              summary_sha256=excluded.summary_sha256
            """,
            (
                campaign_id,
                brief_sha256,
                str(Path(output_path).resolve()),
                output_sha256,
                utc_now(),
                status,
                json.dumps(materials, ensure_ascii=False, sort_keys=True),
                summary_json,
                hashlib.sha256(summary_json.encode("utf-8")).hexdigest(),
            ),
        )
        self._conn.commit()

    def list_campaign_outcomes(
        self, brief_sha256: str, *, exclude_campaign_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Recorded campaign summaries for exactly this brief hash, oldest first.

        Malformed JSON in a row yields ``None`` for that field instead of raising, so one bad
        row cannot hide the valid rows. History readers decide what to reject and why.
        """
        rows = self._conn.execute(
            """
            SELECT campaign_id, brief_sha256, output_path, output_sha256, recorded_at,
                   status, materials_json, summary_json, summary_sha256
            FROM campaign_outcomes
            WHERE brief_sha256 = ? AND campaign_id != ?
            ORDER BY recorded_at, campaign_id
            """,
            (brief_sha256, exclude_campaign_id or ""),
        ).fetchall()

        def _parse(text: Any) -> Any:
            try:
                return json.loads(text)
            except (TypeError, ValueError):
                return None

        return [
            {
                "campaign_id": str(row["campaign_id"]),
                "brief_sha256": str(row["brief_sha256"]),
                "output_path": str(row["output_path"]),
                "output_sha256": str(row["output_sha256"]),
                "recorded_at": str(row["recorded_at"]),
                "status": str(row["status"]),
                "materials": _parse(row["materials_json"]),
                "summary": _parse(row["summary_json"]),
                "summary_sha256": str(row["summary_sha256"]),
                "summary_json": str(row["summary_json"]),
            }
            for row in rows
        ]

    def describe_campaign_environments(
        self, campaign_id: str, run_ids: set[str] | None = None
    ) -> dict[str, Any]:
        """Summarize observed per-run research sandbox environments for trusted metadata."""
        rows = self._conn.execute(
            """
            SELECT cr.run_id AS run_id, r.out_dir AS out_dir
            FROM campaign_runs cr
            JOIN runs r ON r.run_id = cr.run_id
            WHERE cr.campaign_id = ?
            ORDER BY cr.attached_at, cr.run_id
            """,
            (campaign_id,),
        ).fetchall()
        per_run: dict[str, dict[str, Any]] = {}
        images: set[str] = set()
        for row in rows:
            rid = str(row["run_id"])
            if run_ids is not None and rid not in run_ids:
                continue
            meta = load_run_manifest(Path(row["out_dir"])) or {}
            senv = meta.get("sandbox_env")
            if isinstance(senv, dict) and senv:
                per_run[rid] = senv
                img = str(senv.get("image") or "")
                if img:
                    images.add(img)
        return {
            "runs": per_run,
            "distinct_images": sorted(images),
            "heterogeneous_environments": len(images) > 1,
        }


def numbered_passage(text: str, start_line: int = 1) -> str:
    """Format text with absolute line numbers for tool responses."""
    lines = text.splitlines() or [text]
    return "\n".join(f"{start_line + i}| {line}" for i, line in enumerate(lines))
