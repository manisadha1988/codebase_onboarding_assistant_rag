"""Pure-ASGI middleware: request correlation, access logs, and HTTP metrics.

Pure ASGI (not BaseHTTPMiddleware) so it adds no per-request task overhead and sees the
real status code of streamed responses.
"""

from __future__ import annotations

import logging
import re
import uuid
from time import perf_counter
from typing import Any

from starlette.datastructures import MutableHeaders

from codebase_rag.logging_setup import log_event, request_id_var
from codebase_rag.metrics import HTTP_LATENCY, HTTP_REQUESTS

_logger = logging.getLogger("codebase_rag.http")
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_RUN_PATH = re.compile(r"^/api/ingest/[^/]+$")
_KNOWN_ROUTES = frozenset({"/", "/health", "/metrics", "/api/repos", "/api/faqs", "/api/chat", "/api/ingest"})


class RequestContextMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = _header(scope, b"x-request-id")
        request_id = incoming if incoming and _SAFE_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = perf_counter()
        status_code = 500

        async def send_with_request_id(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            elapsed = perf_counter() - started
            route = _route_label(scope["path"])
            method = scope["method"]
            HTTP_REQUESTS.inc(method=method, route=route, status=str(status_code))
            HTTP_LATENCY.observe(elapsed, route=route)
            log_event(
                _logger,
                "http.request",
                method=method,
                route=route,
                status=status_code,
                latency_ms=round(elapsed * 1000, 2),
            )
            request_id_var.reset(token)


def _header(scope: dict[str, Any], name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key == name:
            return value.decode("latin-1")
    return None


def _route_label(path: str) -> str:
    """Collapse high-cardinality paths (run ids) so metrics stay bounded."""
    if _RUN_PATH.match(path):
        return "/api/ingest/{run_id}"
    if path.startswith("/static/"):
        return "/static"
    return path if path in _KNOWN_ROUTES else "other"
