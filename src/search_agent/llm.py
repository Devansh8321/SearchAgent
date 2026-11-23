"""Shared chat-completions helper: light pacing + 429 retry/backoff + provider logs."""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

_pace_lock = threading.Lock()
_last_request = 0.0

# Popped from kwargs before calling the OpenAI client.
_LOG_KEYS = (
    "provider_log_dir",
    "provider_log_prefix",
    "provider_log_turn",
    "provider_log_kind",
)


def _env_float(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def min_interval_sec() -> float:
    """Minimum gap between chat calls. ``LLM_MIN_INTERVAL_SEC`` (default 0.5)."""
    return max(0.0, _env_float("LLM_MIN_INTERVAL_SEC", 0.5))


def max_retries() -> int:
    """Extra attempts after the first failure. ``LLM_MAX_RETRIES`` (default 4)."""
    return max(0, _env_int("LLM_MAX_RETRIES", 4))


def retry_base_sec() -> float:
    return max(0.1, _env_float("LLM_RETRY_BASE_SEC", 2.0))


def retry_max_sec() -> float:
    return max(retry_base_sec(), _env_float("LLM_RETRY_MAX_SEC", 30.0))


def _pace() -> None:
    global _last_request
    interval = min_interval_sec()
    if interval <= 0:
        with _pace_lock:
            _last_request = time.monotonic()
        return
    with _pace_lock:
        now = time.monotonic()
        wait = interval - (now - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def is_rate_limit_error(exc: BaseException) -> bool:
    if type(exc).__name__ in {"RateLimitError", "APIRateLimitError"}:
        return True
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True
    return False


def _retry_after_sec(exc: BaseException, attempt: int) -> float:
    """Prefer Retry-After when present; else exponential backoff with jitter."""
    header_val: Any = None
    response = getattr(exc, "response", None)
    if response is not None:
        headers = getattr(response, "headers", None) or {}
        try:
            header_val = headers.get("retry-after") or headers.get("Retry-After")
        except Exception:
            header_val = None
    if header_val is not None:
        try:
            return max(0.0, min(float(header_val), retry_max_sec()))
        except (TypeError, ValueError):
            pass
    base = retry_base_sec() * (2**attempt)
    capped = min(base, retry_max_sec())
    jitter = random.uniform(0.0, min(1.0, capped * 0.1))
    return capped + jitter


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    """Best-effort conversion for OpenAI SDK objects and nested structures."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _jsonable(dump(exclude_none=True))
        except TypeError:
            try:
                return _jsonable(dump())
            except Exception:
                pass
    dict_fn = getattr(value, "dict", None)
    if callable(dict_fn):
        try:
            return _jsonable(dict_fn())
        except Exception:
            pass
    if hasattr(value, "__dict__") and not isinstance(value, type):
        try:
            return _jsonable(vars(value))
        except Exception:
            pass
    return str(value)


def _response_payload(response: Any) -> dict[str, Any]:
    raw = _jsonable(response)
    if isinstance(raw, dict):
        message = None
        choices = raw.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
        return {
            "id": raw.get("id"),
            "model": raw.get("model"),
            "usage": raw.get("usage"),
            "message": message,
            "choices": choices,
        }
    return {"raw": raw}


def write_provider_log(
    *,
    log_dir: Path,
    prefix: str,
    turn: int,
    kind: str,
    request: dict[str, Any],
    response: Any,
    retries: list[dict[str, Any]],
    started_at: str,
    ended_at: str,
) -> Path:
    """Write ``{prefix}_{turn:04d}.json`` under ``log_dir``."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{prefix}_{turn:04d}.json"
    payload = {
        "kind": kind,
        "prefix": prefix,
        "turn": turn,
        "started_at": started_at,
        "ended_at": ended_at,
        "request": _jsonable(request),
        "response": _response_payload(response),
        "retries": list(retries),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return path


def chat_completions_create(client: Any, **kwargs: Any) -> Any:
    """``client.chat.completions.create`` with pacing, 429 backoff, optional provider logs.

    Env:
      LLM_MIN_INTERVAL_SEC  — gap between calls (default 0.5; 0 disables)
      LLM_MAX_RETRIES       — retries after first failure (default 4)
      LLM_RETRY_BASE_SEC    — backoff base (default 2)
      LLM_RETRY_MAX_SEC     — backoff cap (default 30)

    Optional logging kwargs (not forwarded to the client):
      provider_log_dir      — directory for ``{prefix}_{turn:04d}.json``
      provider_log_prefix   — e.g. ``research01`` or ``supervisor``
      provider_log_turn     — 1-based turn index
      provider_log_kind     — ``agent_turn`` or ``extract`` (default agent_turn)
    """
    log_dir = kwargs.pop("provider_log_dir", None)
    log_prefix = kwargs.pop("provider_log_prefix", None)
    log_turn = kwargs.pop("provider_log_turn", None)
    log_kind = str(kwargs.pop("provider_log_kind", "agent_turn") or "agent_turn")
    create_kwargs = dict(kwargs)
    request_snapshot = _jsonable(create_kwargs)

    attempts = max_retries() + 1
    last_exc: BaseException | None = None
    retries: list[dict[str, Any]] = []
    started_at = _utc_now()

    for attempt in range(attempts):
        _pace()
        try:
            response = client.chat.completions.create(**create_kwargs)
            if (
                log_dir is not None
                and log_prefix is not None
                and log_turn is not None
            ):
                try:
                    write_provider_log(
                        log_dir=Path(log_dir),
                        prefix=str(log_prefix),
                        turn=int(log_turn),
                        kind=log_kind,
                        request=request_snapshot
                        if isinstance(request_snapshot, dict)
                        else {"raw": request_snapshot},
                        response=response,
                        retries=retries,
                        started_at=started_at,
                        ended_at=_utc_now(),
                    )
                except Exception:
                    _log.exception(
                        "failed to write provider log %s_%04d",
                        log_prefix,
                        int(log_turn),
                    )
            return response
        except Exception as exc:
            if not is_rate_limit_error(exc) or attempt + 1 >= attempts:
                raise
            last_exc = exc
            wait = _retry_after_sec(exc, attempt)
            retries.append(
                {
                    "attempt": attempt + 1,
                    "error": f"{type(exc).__name__}: {exc}",
                    "slept_sec": round(wait, 3),
                }
            )
            _log.warning(
                "chat rate-limited (attempt %s/%s); sleeping %.1fs",
                attempt + 1,
                attempts,
                wait,
            )
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc
