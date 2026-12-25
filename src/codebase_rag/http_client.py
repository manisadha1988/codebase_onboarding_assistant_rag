"""JSON-over-HTTP client built on the standard library.

Retries transient failures (408/429/5xx and network errors) with exponential backoff and
honours ``Retry-After``. Credentials are passed per request, are never included in error
messages, and proxies are honoured via the standard HTTP(S)_PROXY environment variables.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

from codebase_rag.errors import UpstreamHttpError
from codebase_rag.logging_setup import log_event

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 30.0
_USER_AGENT = "codebase-onboarding-rag/1.0"
_logger = logging.getLogger("codebase_rag.http")


class JsonHttpClient:
    def __init__(
        self,
        *,
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        self._sleep = sleep

    def request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        body: Any = None,
    ) -> Any:
        payload = None if body is None else json.dumps(body).encode("utf-8")
        request_headers = {"Accept": "application/json", "User-Agent": _USER_AGENT}
        if payload is not None:
            request_headers["Content-Type"] = "application/json"
        if headers:
            request_headers.update(headers)

        attempt = 0
        while True:
            request = urllib.request.Request(url, data=payload, headers=request_headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    raw = response.read()
                return _parse_json(raw, method, url)
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRYABLE_STATUS or attempt >= self._max_retries:
                    detail = _read_snippet(exc)
                    raise UpstreamHttpError(
                        f"{method} {_redact(url)} failed with HTTP {exc.code}: {detail}",
                        status=exc.code,
                    ) from exc
                delay = _retry_after(exc) or self._backoff * (2**attempt)
                reason = f"http_{exc.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt >= self._max_retries:
                    raise UpstreamHttpError(
                        f"{method} {_redact(url)} failed: {exc.__class__.__name__}", status=0
                    ) from exc
                delay = self._backoff * (2**attempt)
                reason = exc.__class__.__name__

            attempt += 1
            log_event(
                _logger,
                "http.retry",
                level=logging.WARNING,
                method=method,
                url=_redact(url),
                reason=reason,
                attempt=attempt,
                delay_s=round(delay, 2),
            )
            self._sleep(delay)


def _parse_json(raw: bytes, method: str, url: str) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UpstreamHttpError(f"{method} {_redact(url)} returned invalid JSON", status=0) from exc


def _redact(url: str) -> str:
    """Drop query strings so tokens passed as parameters never reach logs."""
    return url.split("?", 1)[0]


def _read_snippet(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read(400).decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    headers = exc.headers
    if headers is None:
        return None
    value = headers.get("Retry-After")
    if not value:
        return None
    try:
        return min(float(value), MAX_RETRY_AFTER_SECONDS)
    except ValueError:
        return None
