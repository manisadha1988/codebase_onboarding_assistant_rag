"""Anthropic Messages API client (plain HTTPS, no vendor SDK required)."""

from __future__ import annotations

import logging

from codebase_rag.errors import LLMError, UpstreamHttpError
from codebase_rag.http_client import JsonHttpClient
from codebase_rag.llm.base import LLMResponse
from codebase_rag.logging_setup import log_event
from codebase_rag.metrics import LLM_CALLS

_ANTHROPIC_VERSION = "2023-06-01"
_logger = logging.getLogger("codebase_rag.llm.anthropic")


class AnthropicClient:
    provider = "anthropic"

    def __init__(
        self,
        *,
        http: JsonHttpClient,
        api_key: str,
        model: str,
        base_url: str = "https://api.anthropic.com",
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> None:
        self._http = http
        self._api_key = api_key
        self.model = model
        self._url = f"{base_url.rstrip('/')}/v1/messages"
        self._max_tokens = max_tokens
        self._temperature = temperature

    def complete(self, *, system: str, user: str) -> LLMResponse:
        body = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        headers = {"x-api-key": self._api_key, "anthropic-version": _ANTHROPIC_VERSION}
        try:
            response = self._http.request_json("POST", self._url, headers=headers, body=body)
        except UpstreamHttpError as exc:
            LLM_CALLS.inc(provider=self.provider, outcome="error")
            log_event(_logger, "llm.error", level=logging.ERROR, model=self.model, status=exc.upstream_status)
            raise LLMError(f"LLM request failed: {exc.message}") from exc

        text = "".join(
            block.get("text", "")
            for block in (response or {}).get("content", [])
            if block.get("type") == "text"
        ).strip()
        if not text:
            LLM_CALLS.inc(provider=self.provider, outcome="empty")
            raise LLMError("LLM returned an empty response")

        usage = (response or {}).get("usage", {})
        LLM_CALLS.inc(provider=self.provider, outcome="ok")
        return LLMResponse(
            text=text,
            model=str(response.get("model", self.model)),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
        )
