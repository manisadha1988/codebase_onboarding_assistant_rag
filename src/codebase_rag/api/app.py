"""HTTP API (Starlette). Thin: validates input, calls the orchestrator, maps errors to JSON."""

from __future__ import annotations

import hmac
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError as PydanticValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from codebase_rag import __version__
from codebase_rag.api.middleware import RequestContextMiddleware
from codebase_rag.api.schemas import (
    ChatRequest,
    IngestRequest,
    chat_payload,
    faq_payload,
    repo_payload,
    run_payload,
)
from codebase_rag.container import Container
from codebase_rag.errors import (
    InvalidRequestError,
    RagError,
    UnauthorizedError,
)
from codebase_rag.logging_setup import log_event, request_id_var
from codebase_rag.metrics import REGISTRY
from codebase_rag.sources import parse_github_repo

_logger = logging.getLogger("codebase_rag.api")


def build_app(container: Container) -> Starlette:
    web_dir = Path(container.settings.app.web_dir)
    routes: list[Route | Mount] = [
        Route("/", _index, methods=["GET"]),
        Route("/health", _health, methods=["GET"]),
        Route("/metrics", _metrics, methods=["GET"]),
        Route("/api/repos", _list_repos, methods=["GET"]),
        Route("/api/faqs", _list_faqs, methods=["GET"]),
        Route("/api/chat", _chat, methods=["POST"]),
        Route("/api/ingest", _start_ingest, methods=["POST"]),
        Route("/api/ingest/{run_id}", _ingest_status, methods=["GET"]),
    ]
    if web_dir.is_dir():
        routes.append(Mount("/static", app=StaticFiles(directory=web_dir), name="static"))

    app = Starlette(
        routes=routes,
        middleware=[Middleware(RequestContextMiddleware)],
        exception_handlers={RagError: _rag_error_handler},
    )
    app.state.container = container
    return app


# --- handlers ---------------------------------------------------------------


async def _index(request: Request) -> Response:
    index = Path(_container(request).settings.app.web_dir) / "index.html"
    return FileResponse(index)


async def _health(request: Request) -> Response:
    container = _container(request)
    return JSONResponse(
        {
            "status": "ok",
            "version": __version__,
            "environment": container.settings.app.environment,
            "llm": container.llm.provider if container.llm else "extractive",
            "embeddings": container.embedder.fingerprint,
        }
    )


async def _metrics(_: Request) -> Response:
    return PlainTextResponse(REGISTRY.render(), media_type="text/plain; version=0.0.4; charset=utf-8")


async def _list_repos(request: Request) -> Response:
    container = _container(request)
    return JSONResponse(
        {
            "default_repo": container.settings.app.default_repo,
            "repos": [repo_payload(repo) for repo in container.chunk_store.list_repos()],
        }
    )


async def _list_faqs(request: Request) -> Response:
    container = _container(request)
    faqs = await run_in_threadpool(container.faq_store.list_active)
    return JSONResponse({"faqs": [faq_payload(faq) for faq in faqs]})


async def _chat(request: Request) -> Response:
    container = _container(request)
    payload = await _json_body(request)
    try:
        body = ChatRequest.model_validate(payload)
    except PydanticValidationError as exc:
        return _validation_response(exc)

    answer = await run_in_threadpool(
        container.orchestrator.answer,
        question=body.question,
        repo_id=body.repo_id,
        faq_id=body.faq_id,
        request_id=_request_id(request),
    )
    return JSONResponse(chat_payload(answer))


async def _start_ingest(request: Request) -> Response:
    container = _container(request)
    _require_api_key(request)
    payload = await _json_body(request)
    try:
        body = IngestRequest.model_validate(payload)
        spec = parse_github_repo(body.repo, ref=body.ref)
    except PydanticValidationError as exc:
        return _validation_response(exc)
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from exc

    run = container.jobs.submit(spec)
    log_event(_logger, "ingest.accepted", run_id=run.run_id, repo=run.repo_id)
    return JSONResponse(run_payload(run), status_code=202)


async def _ingest_status(request: Request) -> Response:
    run = _container(request).jobs.get(request.path_params["run_id"])
    return JSONResponse(run_payload(run))


# --- helpers ----------------------------------------------------------------


def _container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


def _request_id(_: Request) -> str:
    return request_id_var.get()


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _require_api_key(request: Request) -> None:
    """Protect ingestion. Without a key, only a loopback-bound development server stays open."""
    container = _container(request)
    expected = container.settings.secrets.api_key
    if expected is None:
        open_for_dev = (
            container.settings.app.environment != "production"
            and container.settings.server.host in _LOOPBACK_HOSTS
        )
        if not open_for_dev:
            raise UnauthorizedError(
                "RAG_API_KEY must be configured to enable ingestion outside local development"
            )
        return
    provided = request.headers.get("x-api-key", "")
    if not hmac.compare_digest(provided.encode("utf-8"), expected.get_secret_value().encode("utf-8")):
        raise UnauthorizedError("missing or invalid X-API-Key header")


async def _json_body(request: Request) -> Any:
    try:
        return await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidRequestError("request body must be valid JSON") from exc


def _validation_response(exc: PydanticValidationError) -> JSONResponse:
    details = json.loads(exc.json(include_url=False, include_context=False))
    return JSONResponse(
        {"error": {"code": "validation_error", "message": "invalid request", "details": details}},
        status_code=422,
    )


async def _rag_error_handler(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, RagError)
    level = logging.WARNING if exc.status_code < 500 else logging.ERROR
    log_event(
        _logger,
        "request.error",
        level=level,
        code=exc.code,
        status=exc.status_code,
        message=exc.message,
    )
    return JSONResponse(
        {"error": {"code": exc.code, "message": exc.message}},
        status_code=exc.status_code,
    )
