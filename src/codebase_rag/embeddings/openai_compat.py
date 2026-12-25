"""Embedder for any OpenAI-compatible ``/embeddings`` endpoint."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from codebase_rag.embeddings.base import l2_normalize
from codebase_rag.errors import EmbeddingError, UpstreamHttpError
from codebase_rag.http_client import JsonHttpClient


class OpenAICompatibleEmbedder:
    def __init__(
        self,
        *,
        http: JsonHttpClient,
        api_key: str,
        base_url: str,
        model: str,
        dimensions: int,
        batch_size: int = 64,
    ) -> None:
        self._http = http
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/embeddings"
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    @property
    def fingerprint(self) -> str:
        return f"openai:{self._model}:{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimensions), dtype=np.float32)
        rows: list[np.ndarray] = []
        for start in range(0, len(texts), self._batch_size):
            rows.append(self._request(list(texts[start : start + self._batch_size])))
        return l2_normalize(np.vstack(rows))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._request([text])[0])

    def _request(self, inputs: list[str]) -> np.ndarray:
        body: dict[str, object] = {"model": self._model, "input": inputs}
        body["dimensions"] = self._dimensions
        try:
            response = self._http.request_json(
                "POST",
                self._url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                body=body,
            )
        except UpstreamHttpError as exc:
            raise EmbeddingError(f"embedding request failed: {exc.message}") from exc
        try:
            ordered = sorted(response["data"], key=lambda item: item["index"])
            vectors = np.asarray([item["embedding"] for item in ordered], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError("malformed embeddings response") from exc
        if vectors.shape != (len(inputs), self._dimensions):
            raise EmbeddingError(
                f"expected vectors of shape ({len(inputs)}, {self._dimensions}), got {vectors.shape}"
            )
        return vectors
