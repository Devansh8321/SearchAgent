"""Host-owned Bash execution registry and deterministic local-probe validation (V5A).

Every model-issued Bash command is persisted under ``runs/<run-id>/executions/``
(outside the researcher-writable ``workspace/``) before its ``execution_id`` is
returned to the model. Internal host housekeeping commands are never recorded here.

Probe quotes must match an exact contiguous substring of a single retained output
segment of a successfully completed execution (status == 'completed', exit_code == 0).
No Unicode or whitespace normalization is applied, and there is no 16-character minimum.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .sandbox import DECODING_POLICY, EXECUTION_STATUSES

EXECUTION_ID_RE = re.compile(r"^exec_\d{6}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_RUN_EXECUTION_BYTES = 32 * 1024 * 1024  # 32 MiB per-run retained snapshot cap
LEAD_PREVIEW_CHARS = 240

# Host-generated preview/timeout markers that are never captured command output.
_SYNTHETIC_MARKER_RE = re.compile(
    r"\[\.\.\.\s+\d+\s+characters?\s+(?:cut|omitted\s+from\s+preview)\s+\.\.\.\]"
    r"|\[\.\.\.\s+output\s+truncated\s+\(\d+\s+bytes\s+omitted\s+from\s+capture\)\s+\.\.\.\]"
    r"|\[killed:\s+the\s+command\s+ran\s+longer\s+than\s+\d+\s+s\]"
)


class ExecutionError(RuntimeError):
    """Host execution record missing, tampered, or unauthorized."""


ExecutionResolver = Callable[
    [str, str], tuple[dict[str, Any] | None, Path | None, str | None]
]


def _compact_preview(text: str, limit: int = LEAD_PREVIEW_CHARS) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


class ExecutionStore:
    """Append-only host registry for model-issued Bash executions in one run."""

    def __init__(
        self,
        root: Path,
        *,
        run_id: str,
        max_run_bytes: int = MAX_RUN_EXECUTION_BYTES,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.max_run_bytes = max_run_bytes
        self.records: dict[str, dict[str, Any]] = {}
        self._next_id = 1
        self._stored_bytes = 0

    def add(
        self,
        command: str,
        captured: dict[str, Any],
        *,
        tool_call_id: str = "",
    ) -> dict[str, Any]:
        """Persist snapshot + index row before returning execution_id to the model."""
        status = str(captured.get("status") or "infra_error")
        if status not in EXECUTION_STATUSES:
            status = "infra_error"
        execution_id = f"exec_{self._next_id:06d}"
        self._next_id += 1

        raw_segments = [str(s) for s in (captured.get("segments") or [])]
        total_bytes = int(captured.get("total_bytes") or 0)
        retained_bytes = int(captured.get("retained_bytes") or 0)
        omitted_bytes = int(captured.get("omitted_bytes") or 0)
        capture_truncated = bool(captured.get("capture_truncated", False))
        decoding = str(captured.get("decoding") or DECODING_POLICY)

        snapshot: dict[str, Any] = {
            "version": 1,
            "decoding": decoding,
            "capture_truncated": capture_truncated,
            "total_bytes": total_bytes,
            "omitted_bytes": omitted_bytes,
            "segments": raw_segments,
        }
        snapshot_bytes = json.dumps(
            snapshot, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")

        storage_cap_exceeded = False
        if (
            raw_segments
            and self._stored_bytes + len(snapshot_bytes) > self.max_run_bytes
        ):
            storage_cap_exceeded = True
            capture_truncated = True
            retained_bytes = 0
            omitted_bytes = max(total_bytes, omitted_bytes)
            snapshot = {
                "version": 1,
                "decoding": decoding,
                "capture_truncated": True,
                "total_bytes": total_bytes,
                "omitted_bytes": omitted_bytes,
                "segments": [],
                "storage_cap_exceeded": True,
            }
            snapshot_bytes = json.dumps(
                snapshot, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")

        snapshot_sha256 = hashlib.sha256(snapshot_bytes).hexdigest()
        snapshot_file = f"{snapshot_sha256}.json"
        snapshot_path = self.root / snapshot_file
        if not snapshot_path.exists():
            snapshot_path.write_bytes(snapshot_bytes)
            self._stored_bytes += len(snapshot_bytes)

        first_seg = snapshot["segments"][0] if snapshot["segments"] else ""
        record: dict[str, Any] = {
            "execution_id": execution_id,
            "run_id": self.run_id,
            "tool_call_id": str(tool_call_id or ""),
            "command": str(command),
            "workdir": str(captured.get("workdir") or "/work"),
            "status": status,
            "exit_code": captured.get("exit_code"),
            "timed_out": bool(captured.get("timed_out", False)),
            "infra_error": captured.get("infra_error"),
            "started_at": str(captured.get("started_at") or ""),
            "duration_ms": int(captured.get("duration_ms") or 0),
            "sandbox_env": dict(captured.get("sandbox_env") or {}),
            "snapshot_sha256": snapshot_sha256,
            "snapshot_file": snapshot_file,
            "decoding": decoding,
            "total_bytes": total_bytes,
            "retained_bytes": retained_bytes,
            "omitted_bytes": omitted_bytes,
            "capture_truncated": capture_truncated,
            "preview_truncated": bool(captured.get("output_truncated", False)),
            "segment_count": len(snapshot["segments"]),
            "storage_cap_exceeded": storage_cap_exceeded,
            "output_preview": _compact_preview(first_seg),
        }
        with (self.root / "index.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        self.records[execution_id] = record
        return record

    def get(self, execution_id: str) -> dict[str, Any] | None:
        return self.records.get(execution_id)

    def list_records(self) -> list[dict[str, Any]]:
        return list(self.records.values())


def read_execution_snapshot(root: Path, snapshot_sha256: str) -> dict[str, Any]:
    """Load and SHA-256-verify a stored execution snapshot."""
    sha = str(snapshot_sha256 or "").strip().lower()
    if not _SHA256_HEX_RE.fullmatch(sha):
        raise ExecutionError(f"invalid execution snapshot sha256 {snapshot_sha256!r}")
    root_resolved = Path(root).resolve()
    path = (root_resolved / f"{sha}.json").resolve()
    if not path.is_relative_to(root_resolved):
        raise ExecutionError("execution snapshot path escapes executions root")
    if not path.is_file():
        raise ExecutionError(f"execution snapshot {sha[:12]} is missing")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != sha:
        raise ExecutionError(
            f"execution snapshot {sha[:12]} failed SHA-256 integrity check"
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExecutionError(f"execution snapshot {sha[:12]} is malformed JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise ExecutionError(f"execution snapshot {sha[:12]} missing segments list")
    if any(not isinstance(seg, str) for seg in payload["segments"]):
        raise ExecutionError(f"execution snapshot {sha[:12]} has non-string segment")
    return payload


def load_execution_index(out_dir: Path) -> dict[str, dict[str, Any]]:
    """Read ``<out_dir>/executions/index.jsonl`` into an ``execution_id -> record`` map."""
    index_path = Path(out_dir) / "executions" / "index.jsonl"
    if not index_path.is_file():
        return {}
    records: dict[str, dict[str, Any]] = {}
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        eid = str(rec.get("execution_id") or "")
        if eid:
            records[eid] = rec
    return records


def _bridges_segments(quote: str, segments: list[str]) -> bool:
    """Detect a quote that attempts to splice text across a head/tail capture gap."""
    if len(segments) < 2 or not quote:
        return False
    head, tail = segments[0], segments[-1]
    for split in range(1, len(quote)):
        left, right = quote[:split], quote[split:]
        if head.endswith(left) and tail.startswith(right):
            return True
    # Also catch newline-joined splice across head and tail.
    if "\n" in quote:
        left, right = quote.split("\n", 1)
        if (
            left
            and right
            and left in head
            and right in tail
            and quote not in head
            and quote not in tail
        ):
            return True
    return False


def validate_local_probes(
    probes: Any,
    *,
    resolve_execution: ExecutionResolver,
    default_run_id: str | None = None,
    authorized_run_ids: set[str] | None = None,
    require_run_id: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int]]:
    """Verify submitted local_probes against host-owned execution records.

    Returns ``(verified_probes, structured_errors, valid_indices)``.
    Empty ``probes`` list is valid and returns empty tuples.
    """
    if not isinstance(probes, list):
        return (
            [],
            [{"code": "invalid_probes", "message": "local_probes must be a list"}],
            [],
        )
    if not probes:
        return [], [], []

    verified: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    valid_indices: list[int] = []

    for index, item in enumerate(probes):
        where = f"local_probes[{index}]"
        if not isinstance(item, dict):
            errors.append(
                {"index": index, "code": "invalid_fields", "message": f"{where} must be an object."}
            )
            continue

        exec_id = item.get("execution_id")
        quote = item.get("output_quote")
        claim = item.get("claim")
        limitations = item.get("limitations")
        run_id_raw = (
            item.get("run_id")
            if require_run_id
            else (item.get("run_id") or default_run_id)
        )

        if require_run_id and (not isinstance(run_id_raw, str) or not run_id_raw.strip()):
            errors.append(
                {
                    "index": index,
                    "code": "missing_run_id",
                    "message": f"{where}.run_id must be a nonempty string.",
                }
            )
            continue
        run_id = str(run_id_raw or "").strip()

        if not isinstance(exec_id, str) or not exec_id.strip():
            errors.append(
                {
                    "index": index,
                    "code": "invalid_execution_id",
                    "message": f"{where}.execution_id must be a nonempty string.",
                }
            )
            continue
        exec_id = exec_id.strip()

        if not isinstance(quote, str) or not quote.strip():
            errors.append(
                {
                    "index": index,
                    "code": "empty_output_quote",
                    "message": f"{where}.output_quote must be a nonempty string.",
                }
            )
            continue

        if not isinstance(claim, str) or not claim.strip():
            errors.append(
                {
                    "index": index,
                    "code": "empty_claim",
                    "message": f"{where}.claim must be a nonempty string.",
                }
            )
            continue

        if (
            not isinstance(limitations, list)
            or not limitations
            or any(not isinstance(lim, str) or not lim.strip() for lim in limitations)
        ):
            errors.append(
                {
                    "index": index,
                    "code": "missing_limitations",
                    "message": (
                        f"{where}.limitations must be a nonempty array of nonempty strings."
                    ),
                }
            )
            continue

        if authorized_run_ids is not None and run_id not in authorized_run_ids:
            errors.append(
                {
                    "index": index,
                    "code": "unauthorized_run",
                    "message": (
                        f"{where}.run_id {run_id!r} does not identify a research run "
                        "in this campaign."
                    ),
                }
            )
            continue

        record, exec_root, resolve_err = resolve_execution(run_id, exec_id)
        if resolve_err or record is None or exec_root is None:
            errors.append(
                {
                    "index": index,
                    "code": "unregistered_execution",
                    "message": (
                        f"{where}.execution_id {exec_id!r} was not recorded"
                        + (f" in run {run_id!r}" if run_id else " in this run")
                        + (f" ({resolve_err})" if resolve_err else "")
                        + "."
                    ),
                }
            )
            continue

        status = str(record.get("status") or "")
        exit_code = record.get("exit_code")
        if (
            status != "completed"
            or exit_code != 0
            or record.get("timed_out")
            or record.get("infra_error")
        ):
            errors.append(
                {
                    "index": index,
                    "code": "ineligible_execution",
                    "message": (
                        f"{where} references {exec_id} which is not eligible as a probe "
                        f"(status={status!r}, exit_code={exit_code!r}). Only successfully "
                        "completed commands with exit_code=0 may be cited as probes."
                    ),
                }
            )
            continue

        try:
            snapshot = read_execution_snapshot(exec_root, str(record.get("snapshot_sha256") or ""))
        except ExecutionError as exc:
            errors.append(
                {
                    "index": index,
                    "code": "snapshot_integrity_error",
                    "message": f"{where}: execution snapshot failed verification ({exc}).",
                }
            )
            continue

        segments: list[str] = snapshot["segments"]
        matched_segment = next(
            (seg_idx for seg_idx, seg in enumerate(segments) if quote in seg),
            None,
        )
        if matched_segment is None:
            if _SYNTHETIC_MARKER_RE.search(quote):
                errors.append(
                    {
                        "index": index,
                        "code": "synthetic_truncation_marker",
                        "message": (
                            f"{where}.output_quote contains a synthetic host truncation or "
                            f"timeout marker, which is not captured command output for {exec_id}."
                        ),
                    }
                )
            elif snapshot.get("capture_truncated") and _bridges_segments(quote, segments):
                errors.append(
                    {
                        "index": index,
                        "code": "quote_spans_capture_gap",
                        "message": (
                            f"{where}.output_quote bridges omitted output in truncated "
                            f"capture for {exec_id}. Quote from a single retained segment."
                        ),
                    }
                )
            else:
                errors.append(
                    {
                        "index": index,
                        "code": "output_quote_mismatch",
                        "message": (
                            f"{where}.output_quote is not an exact contiguous substring of "
                            f"recorded output for {exec_id}. Match whitespace and line breaks "
                            "exactly."
                        ),
                    }
                )
            continue

        verified_item: dict[str, Any] = {
            "execution_id": exec_id,
            "output_quote": quote,
            "claim": claim,
            "limitations": list(limitations),
            "command": str(record.get("command") or ""),
            "tool_call_id": str(record.get("tool_call_id") or ""),
            "exit_code": 0,
            "snapshot_sha256": str(record.get("snapshot_sha256") or ""),
            "capture_truncated": bool(snapshot.get("capture_truncated", False)),
            "segment_index": matched_segment,
            "sandbox_env": dict(record.get("sandbox_env") or {}),
            "started_at": str(record.get("started_at") or ""),
        }
        if run_id:
            verified_item["run_id"] = run_id
        verified.append(verified_item)
        valid_indices.append(index)

    return verified, errors, valid_indices


def verify_run_probes(out_dir: Path) -> list[str]:
    """Offline re-verification of ``local_probes`` in ``<out_dir>/result.json``."""
    out_dir = Path(out_dir)
    result_path = out_dir / "result.json"
    if not result_path.is_file():
        return ["result.json is missing"]
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"result.json unreadable: {exc}"]
    probes = result.get("local_probes")
    if probes is None or probes == []:
        return []
    records = load_execution_index(out_dir)
    exec_root = out_dir / "executions"

    def resolve(_run_id: str, eid: str) -> tuple[dict[str, Any] | None, Path | None, str | None]:
        rec = records.get(eid)
        if rec is None:
            return None, None, "not found in executions/index.jsonl"
        return rec, exec_root, None

    _verified, errors, _valid = validate_local_probes(
        probes,
        resolve_execution=resolve,
        default_run_id=str(result.get("run_id") or ""),
        require_run_id=False,
    )
    return [str(e.get("message") or e.get("code")) for e in errors]
