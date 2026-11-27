"""A disposable Docker container in which the model may download, unpack and run things.

Only the run's workspace directory is shared with the host.
- In V4 (`run()`), command output is shown to the model and is not citable evidence;
  files become citable via `read_sandbox_file`.
- In V5 (`run_captured()`), model-issued command output is captured with strict
  capture bounds (separate from model-visible preview truncation) and registered
  outside `/work` by the host execution store (see `probes.py`).
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_IMAGE = "python:3.12-bookworm"  # git, curl, unzip, gcc, make, python
COMMAND_SECONDS = 300
OUTPUT_HEAD, OUTPUT_TAIL = 2_000, 6_000
PREVIEW_HEAD, PREVIEW_TAIL = OUTPUT_HEAD, OUTPUT_TAIL

# Bounded host capture limits (distinct from model-visible preview bounds).
CAPTURE_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB total retained
CAPTURE_HEAD_BYTES = 512 * 1024  # 512 KiB retained prefix when truncated
CAPTURE_TAIL_BYTES = 1_536 * 1024  # 1.5 MiB retained suffix when truncated
_READ_CHUNK_BYTES = 65_536

DECODING_POLICY = "utf-8-replace"
EXECUTION_STATUSES = frozenset({"completed", "nonzero_exit", "timeout", "infra_error"})

SANDBOX_MEMORY_LIMIT = "4g"
SANDBOX_CPU_LIMIT = "2"
SANDBOX_PIDS_LIMIT = 512
_TIMEOUT_KILL_GRACE_SECONDS = 5


class BoundedByteCapture:
    """Stream-oriented bounded capture preserving distinct head and tail segments.

    When total bytes stay within ``max_bytes``, a single complete segment is
    retained. Once exceeded, the first ``head_bytes`` and last ``tail_bytes``
    are kept as two separate segments with ``omitted_bytes`` tracked accurately.
    """

    def __init__(
        self,
        *,
        max_bytes: int = CAPTURE_MAX_BYTES,
        head_bytes: int = CAPTURE_HEAD_BYTES,
        tail_bytes: int = CAPTURE_TAIL_BYTES,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if head_bytes < 0 or tail_bytes < 0 or head_bytes + tail_bytes > max_bytes:
            raise ValueError("head_bytes + tail_bytes must be <= max_bytes")
        self.max_bytes = max_bytes
        self.head_bytes = head_bytes
        self.tail_bytes = tail_bytes
        self.total_bytes = 0
        self._truncated = False
        self._buf = bytearray()
        self._head = b""
        self._tail = bytearray()

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self.total_bytes += len(chunk)
        if not self._truncated:
            if len(self._buf) + len(chunk) <= self.max_bytes:
                self._buf.extend(chunk)
                return
            combined = bytes(self._buf) + chunk
            self._buf.clear()
            self._truncated = True
            self._head = combined[: self.head_bytes]
            remainder = combined[self.head_bytes :]
            if self.tail_bytes > 0:
                self._tail = bytearray(remainder[-self.tail_bytes :])
            else:
                self._tail = bytearray()
            return
        if self.tail_bytes > 0:
            if len(chunk) >= self.tail_bytes:
                self._tail = bytearray(chunk[-self.tail_bytes :])
            else:
                self._tail.extend(chunk)
                excess = len(self._tail) - self.tail_bytes
                if excess > 0:
                    del self._tail[:excess]

    def finish(self) -> dict[str, Any]:
        if not self._truncated:
            raw = bytes(self._buf)
            text = raw.decode("utf-8", errors="replace")
            return {
                "segments": [text],
                "capture_truncated": False,
                "total_bytes": self.total_bytes,
                "retained_bytes": len(raw),
                "omitted_bytes": 0,
                "decoding": DECODING_POLICY,
            }
        head_text = self._head.decode("utf-8", errors="replace")
        tail_text = bytes(self._tail).decode("utf-8", errors="replace")
        segments: list[str] = []
        if self.head_bytes > 0:
            segments.append(head_text)
        if self.tail_bytes > 0:
            segments.append(tail_text)
        retained = len(self._head) + len(self._tail)
        omitted = max(0, self.total_bytes - retained)
        return {
            "segments": segments,
            "capture_truncated": True,
            "total_bytes": self.total_bytes,
            "retained_bytes": retained,
            "omitted_bytes": omitted,
            "decoding": DECODING_POLICY,
        }


def build_output_preview(
    segments: list[str],
    *,
    capture_truncated: bool,
    omitted_bytes: int = 0,
    head_chars: int = PREVIEW_HEAD,
    tail_chars: int = PREVIEW_TAIL,
) -> tuple[str, bool]:
    """Build a bounded model-visible preview without altering stored segments."""
    if not segments:
        if capture_truncated:
            return (
                f"[... output truncated ({omitted_bytes} bytes omitted from capture) ...]",
                True,
            )
        return "", False
    if not capture_truncated and len(segments) == 1:
        text = segments[0]
        if len(text) <= head_chars + tail_chars:
            return text, False
        cut = len(text) - head_chars - tail_chars
        head = text[:head_chars] if head_chars > 0 else ""
        tail = text[-tail_chars:] if tail_chars > 0 else ""
        return (
            f"{head}\n[... {cut} characters omitted from preview ...]\n{tail}",
            True,
        )
    head = segments[0][:head_chars] if head_chars > 0 else ""
    tail = segments[-1][-tail_chars:] if tail_chars > 0 else ""
    return (
        f"{head}\n[... output truncated ({omitted_bytes} bytes omitted from capture) ...]\n{tail}",
        True,
    )


def normalize_legacy_run_result(
    raw: dict[str, Any],
    *,
    sandbox_env: dict[str, Any] | None = None,
    workdir: str = "/work",
) -> dict[str, Any]:
    """Adapt a simple ``{exit_code, output}`` sandbox fake into ``run_captured`` shape."""
    started_at = str(raw.get("started_at") or datetime.now(UTC).isoformat(timespec="seconds"))
    if "segments" in raw and "status" in raw:
        return dict(raw)
    exit_code = raw.get("exit_code")
    timed_out = bool(raw.get("timed_out", False))
    infra_error = raw.get("infra_error")
    if infra_error:
        status = "infra_error"
    elif timed_out:
        status = "timeout"
    elif exit_code == 0:
        status = "completed"
    else:
        status = "nonzero_exit"
    text = str(raw.get("output") or "")
    encoded = text.encode("utf-8", errors="replace")
    segments = [text] if status != "infra_error" else []
    preview, preview_truncated = build_output_preview(segments, capture_truncated=False)
    return {
        "status": status,
        "exit_code": int(exit_code) if isinstance(exit_code, int) else None,
        "timed_out": timed_out,
        "infra_error": str(infra_error) if infra_error else None,
        "workdir": str(raw.get("workdir") or workdir),
        "started_at": started_at,
        "duration_ms": int(raw.get("duration_ms") or 0),
        "segments": segments,
        "decoding": DECODING_POLICY,
        "capture_truncated": False,
        "total_bytes": len(encoded),
        "retained_bytes": len(encoded) if segments else 0,
        "omitted_bytes": 0,
        "output": preview,
        "output_truncated": preview_truncated,
        "sandbox_env": dict(sandbox_env or {}),
    }


def _inspect_image_id(image: str) -> str:
    try:
        done = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if done.returncode == 0:
            return done.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


class Sandbox:
    """Use as a context manager; the container is removed on exit."""

    def __init__(self, workspace: Path, image: str = DEFAULT_IMAGE) -> None:
        self.workspace = workspace
        self.image = image
        self.container = ""
        self.env_info: dict[str, Any] = {
            "image": self.image,
            "image_id": "",
            "container_id": "",
            "workdir": "/work",
            "observed_limits": {
                "cpus": SANDBOX_CPU_LIMIT,
                "memory": SANDBOX_MEMORY_LIMIT,
                "pids_limit": SANDBOX_PIDS_LIMIT,
            },
        }

    def __enter__(self) -> Sandbox:
        self.workspace.mkdir(parents=True, exist_ok=True)
        started = subprocess.run(
            [
                "docker", "run", "--detach", "--rm",
                "--runtime", "runc",  # no GPU needed; an nvidia default runtime starts slowly
                "--user", f"{os.getuid()}:{os.getgid()}",  # workspace files stay ours
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--memory", SANDBOX_MEMORY_LIMIT, "--cpus", SANDBOX_CPU_LIMIT,
                "--pids-limit", str(SANDBOX_PIDS_LIMIT),
                "--env", "HOME=/tmp", "--workdir", "/work",
                "--volume", f"{self.workspace.resolve()}:/work",
                self.image, "sleep", "infinity",
            ],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        if started.returncode:
            raise RuntimeError(f"sandbox did not start: {started.stderr.strip()[-500:]}")
        self.container = started.stdout.strip()
        self.env_info = {
            "image": self.image,
            "image_id": _inspect_image_id(self.image),
            "container_id": self.container[:12],
            "workdir": "/work",
            "observed_limits": {
                "cpus": SANDBOX_CPU_LIMIT,
                "memory": SANDBOX_MEMORY_LIMIT,
                "pids_limit": SANDBOX_PIDS_LIMIT,
            },
        }
        return self

    def __exit__(self, *exc: object) -> None:
        subprocess.run(
            ["docker", "rm", "--force", self.container], capture_output=True, check=False
        )

    def run(self, command: str, timeout: int = COMMAND_SECONDS) -> dict[str, Any]:
        """Run one bash command in /work (V4 / housekeeping interface)."""
        try:
            done = subprocess.run(
                ["docker", "exec", self.container,
                 "timeout", "--signal=KILL", str(timeout), "bash", "-c", command],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout + 30, check=False,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return {"exit_code": 137, "output": f"no reply from the sandbox after {timeout} s"}
        output = done.stdout.decode("utf-8", errors="replace")
        if len(output) > OUTPUT_HEAD + OUTPUT_TAIL:
            cut = len(output) - OUTPUT_HEAD - OUTPUT_TAIL
            output = (
                f"{output[:OUTPUT_HEAD]}\n[... {cut} characters cut ...]\n{output[-OUTPUT_TAIL:]}"
            )
        if done.returncode == 137:
            output += f"\n[killed: the command ran longer than {timeout} s]"
        return {"exit_code": done.returncode, "output": output}

    def run_captured(
        self,
        command: str,
        timeout: int = COMMAND_SECONDS,
        *,
        max_capture_bytes: int = CAPTURE_MAX_BYTES,
    ) -> dict[str, Any]:
        """Run one bash command in /work with bounded capture and explicit outcome status.

        Distinguishes ``completed``, ``nonzero_exit``, ``timeout``, and ``infra_error``
        without inferring timeout solely from exit code 137. Stored output segments never
        contain host truncation markers.
        """
        started_at = datetime.now(UTC).isoformat(timespec="seconds")
        t0 = time.monotonic()
        head_bytes = min(CAPTURE_HEAD_BYTES, max_capture_bytes // 4)
        tail_bytes = max_capture_bytes - head_bytes
        capture = BoundedByteCapture(
            max_bytes=max_capture_bytes,
            head_bytes=head_bytes,
            tail_bytes=tail_bytes,
        )
        cmd = [
            "docker",
            "exec",
            self.container,
            "timeout",
            f"--kill-after={_TIMEOUT_KILL_GRACE_SECONDS}",
            str(timeout),
            "bash",
            "-c",
            command,
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            duration_ms = int((time.monotonic() - t0) * 1000)
            return {
                "status": "infra_error",
                "exit_code": None,
                "timed_out": False,
                "infra_error": f"sandbox exec failed: {exc}",
                "workdir": "/work",
                "started_at": started_at,
                "duration_ms": duration_ms,
                "segments": [],
                "decoding": DECODING_POLICY,
                "capture_truncated": False,
                "total_bytes": 0,
                "retained_bytes": 0,
                "omitted_bytes": 0,
                "output": f"sandbox exec failed: {exc}",
                "output_truncated": False,
                "sandbox_env": dict(self.env_info),
            }

        read_error: list[BaseException] = []

        def _drain() -> None:
            assert proc.stdout is not None
            try:
                while True:
                    chunk = proc.stdout.read(_READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    capture.feed(chunk)
            except BaseException as exc:  # pragma: no cover - defensive pipe drain
                read_error.append(exc)
            finally:
                with contextlib.suppress(OSError):
                    proc.stdout.close()

        reader = threading.Thread(target=_drain, daemon=True)
        reader.start()

        host_timed_out = False
        try:
            proc.wait(timeout=timeout + _TIMEOUT_KILL_GRACE_SECONDS + 15)
        except subprocess.TimeoutExpired:
            host_timed_out = True
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=10)
        reader.join(timeout=10)
        elapsed = time.monotonic() - t0
        duration_ms = int(elapsed * 1000)
        captured = capture.finish()
        exit_code = proc.returncode

        # Distinguish timeout from ordinary nonzero exit (including OOM exit 137).
        # GNU timeout exits 124 on SIGTERM timeout, or 137 if it escalated to SIGKILL
        # after --kill-after grace. Only classify as timeout when elapsed matches budget.
        in_container_timeout = (
            (exit_code == 124 and elapsed >= max(0.0, timeout - 0.5))
            or (
                exit_code == 137
                and elapsed >= max(0.0, timeout + _TIMEOUT_KILL_GRACE_SECONDS - 1.0)
            )
        )
        timed_out = host_timed_out or in_container_timeout
        infra_error: str | None = None
        if read_error:
            infra_error = f"output stream read error: {read_error[0]}"
            status = "infra_error"
        elif timed_out:
            status = "timeout"
        elif exit_code == 0:
            status = "completed"
        else:
            status = "nonzero_exit"

        preview, preview_truncated = build_output_preview(
            captured["segments"],
            capture_truncated=captured["capture_truncated"],
            omitted_bytes=captured["omitted_bytes"],
        )
        return {
            "status": status,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "infra_error": infra_error,
            "workdir": "/work",
            "started_at": started_at,
            "duration_ms": duration_ms,
            "segments": captured["segments"],
            "decoding": captured["decoding"],
            "capture_truncated": captured["capture_truncated"],
            "total_bytes": captured["total_bytes"],
            "retained_bytes": captured["retained_bytes"],
            "omitted_bytes": captured["omitted_bytes"],
            "output": preview,
            "output_truncated": preview_truncated,
            "sandbox_env": dict(self.env_info),
        }
