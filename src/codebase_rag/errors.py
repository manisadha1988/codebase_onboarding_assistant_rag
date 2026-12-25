"""Domain error hierarchy.

Every expected failure is a RagError carrying a stable machine-readable ``code``
and an HTTP-friendly ``status_code``. The API layer maps these directly to
responses, so new failure modes only need a new subclass.
"""

from __future__ import annotations


class RagError(Exception):
    """Base class for expected, user-facing failures."""

    code: str = "rag_error"
    status_code: int = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConfigError(RagError):
    code = "config_error"
    status_code = 500


class InvalidRequestError(RagError):
    code = "invalid_request"
    status_code = 400


class NotFoundError(RagError):
    code = "not_found"
    status_code = 404


class ConflictError(RagError):
    code = "conflict"
    status_code = 409


class UnauthorizedError(RagError):
    code = "unauthorized"
    status_code = 401


class RepoNotIndexedError(RagError):
    code = "repo_not_indexed"
    status_code = 404


class SourceError(RagError):
    """A repository source could not be listed or read."""

    code = "source_error"
    status_code = 502


class UpstreamError(RagError):
    """An external dependency (GitHub, LLM provider, embedding provider) failed."""

    code = "upstream_error"
    status_code = 502


class UpstreamHttpError(UpstreamError):
    """An HTTP call to an upstream service failed after retries."""

    code = "upstream_http_error"

    def __init__(self, message: str, *, status: int) -> None:
        super().__init__(message)
        self.upstream_status = status


class LLMError(UpstreamError):
    code = "llm_error"


class EmbeddingError(UpstreamError):
    code = "embedding_error"
