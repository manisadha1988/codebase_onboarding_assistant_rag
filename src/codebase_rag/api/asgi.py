"""ASGI entry point for production servers.

    uvicorn codebase_rag.api.asgi:create_app --factory --host 0.0.0.0 --port 8000

Configuration is read from RAG_CONFIG / config/settings.toml and the environment.
"""

from __future__ import annotations

from starlette.applications import Starlette

from codebase_rag.api.app import build_app
from codebase_rag.config import load_settings
from codebase_rag.container import build_container
from codebase_rag.logging_setup import configure_logging


def create_app() -> Starlette:
    settings = load_settings()
    configure_logging(settings.app.log_level, settings.app.log_json)
    return build_app(build_container(settings))
