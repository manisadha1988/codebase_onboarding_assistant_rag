"""OpenAI Chat Completions client (plain HTTPS, no vendor SDK required).

Works with any OpenAI-compatible ``/chat/completions`` endpoint via ``base_url``.
"""

from __future__ import annotations

import logging

from codebase_rag.errors import LLMError, UpstreamHttpError
from codebase_rag.http_client import JsonHttpClient
from codebase_rag.llm.base import LLMResponse
from codebase_rag.logging_setup import log_event
from codebase_rag.metrics import LLM_CALLS

_logger = logging.getLogger("codebase_rag.llm.openai")


class OpenAIChatClient:
    provider = "openai"

    def __init__(
        self,
        *,
        http: JsonHttpClient,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> None:
        self._http = http
        self._api_key = api_key
        self.model = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._max_tokens = max_tokens
        self._temperature = temperature

    def complete(self, *, system: str, user: str) -> LLMResponse:
        body = {
            "model": self.model,
            "max_completion_tokens": self._max_tokens,
            "temperature": self._temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            response = self._http.request_json("POST", self._url, headers=headers, body=body)
        except UpstreamHttpError as exc:
            LLM_CALLS.inc(provider=self.provider, outcome="error")
            log_event(_logger, "llm.error", level=logging.ERROR, model=self.model, status=exc.upstream_status)
            raise LLMError(f"LLM request failed: {exc.message}") from exc

        choices = (response or {}).get("choices") or []
        text = str(((choices[0] or {}).get("message") or {}).get("content") or "").strip() if choices else ""
        if not text:
            LLM_CALLS.inc(provider=self.provider, outcome="empty")
            raise LLMError("LLM returned an empty response")

        usage = (response or {}).get("usage") or {}
        LLM_CALLS.inc(provider=self.provider, outcome="ok")
        return LLMResponse(
            text=text,
            model=str(response.get("model", self.model)),
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
        )
