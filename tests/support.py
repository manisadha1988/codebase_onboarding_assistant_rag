"""Test helpers: settings factory, in-process ASGI client, and a fake upstream HTTP server."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from codebase_rag.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REPO = PROJECT_ROOT / "examples" / "sample_repo"
FAQ_FILE = PROJECT_ROOT / "config" / "faqs.json"
GOLDEN_FILE = PROJECT_ROOT / "evals" / "golden.json"
WEB_DIR = PROJECT_ROOT / "web"


def make_settings(tmp_path: Path, overrides: dict[str, Any] | None = None) -> Settings:
    data: dict[str, Any] = {
        "app": {
            "web_dir": str(WEB_DIR),
            "log_json": False,
            "log_level": "WARNING",
            "default_repo": "local/sample_repo",
        },
        "storage": {"sqlite_path": str(tmp_path / "rag.db")},
        "faq": {"seed_file": str(FAQ_FILE)},
        "embeddings": {"dimensions": 256},
        "ingestion": {"chunk_max_chars": 600, "chunk_overlap_lines": 2, "files_per_commit": 3},
        "evals": {"report_dir": str(tmp_path / "reports")},
    }
    if overrides:
        data = _deep_merge(data, overrides)
    return Settings.model_validate(data)


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass
class HttpResponse:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


class ASGIClient:
    """Calls an ASGI app directly. Avoids the httpx dependency that Starlette's TestClient needs."""

    def __init__(self, app: Any) -> None:
        self._app = app

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        headers: dict[str, str] | None = None,
        raw_body: bytes | None = None,
    ) -> HttpResponse:
        return asyncio.run(self._request(method, path, json_body, headers or {}, raw_body))

    def get(self, path: str, **kwargs: Any) -> HttpResponse:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> HttpResponse:
        return self.request("POST", path, **kwargs)

    async def _request(
        self,
        method: str,
        path: str,
        json_body: Any,
        headers: dict[str, str],
        raw_body: bytes | None,
    ) -> HttpResponse:
        if raw_body is not None:
            body = raw_body
        elif json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
        else:
            body = b""
        raw_headers = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
        if json_body is not None or raw_body is not None:
            raw_headers.append((b"content-type", b"application/json"))
        path_only, _, query = path.partition("?")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path_only,
            "raw_path": path_only.encode(),
            "root_path": "",
            "query_string": query.encode(),
            "headers": raw_headers,
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
        }
        pending = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive() -> dict[str, Any]:
            if pending:
                return pending.pop(0)
            await asyncio.sleep(0)
            return {"type": "http.disconnect"}

        status = 0
        response_headers: dict[str, str] = {}
        chunks: list[bytes] = []

        async def send(message: dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                response_headers.update(
                    {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message["headers"]}
                )
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self._app(scope, receive, send)
        return HttpResponse(status=status, headers=response_headers, body=b"".join(chunks))


Handler = Callable[[str, str, bytes, dict[str, str]], tuple[int, Any, dict[str, str]]]


@dataclass
class RecordedCall:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


@dataclass
class FakeUpstream:
    """A real HTTP server on 127.0.0.1 that answers with whatever ``handler`` returns."""

    handler: Handler
    calls: list[RecordedCall] = field(default_factory=list)
    _server: ThreadingHTTPServer | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> FakeUpstream:
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                # HTTP header names are case-insensitive; normalise so assertions are stable.
                headers = {k.lower(): v for k, v in self.headers.items()}
                upstream.calls.append(RecordedCall(self.command, self.path, headers, body))
                status, payload, extra = upstream.handler(self.command, self.path, body, headers)
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                for key, value in extra.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = _serve
            do_POST = _serve

            def log_message(self, *_: Any) -> None:  # silence test output
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
