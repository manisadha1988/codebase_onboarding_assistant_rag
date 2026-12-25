"""Offline embedder based on feature hashing.

Each token is hashed into a fixed-size vector with a signed bucket, which makes the
embedding deterministic across processes (no ``hash()`` randomisation) and needs no model
download or network access. It is a strong lexical baseline for code search. For true
semantic matching, configure ``embeddings.provider = "openai"`` or implement ``Embedder``
for a local model.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from codebase_rag.embeddings.base import l2_normalize
from codebase_rag.retrieval.tokenize import tokenize

_VERSION = "v1"


class HashingEmbedder:
    def __init__(self, dimensions: int = 512) -> None:
        if dimensions < 32:
            raise ValueError("dimensions must be at least 32")
        self._dimensions = dimensions

    @property
    def fingerprint(self) -> str:
        return f"hashing:{_VERSION}:{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimensions), dtype=np.float32)
        return l2_normalize(np.vstack([self._vector(text) for text in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._vector(text))

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self._dimensions, dtype=np.float32)
        for token, count in Counter(tokenize(text)).items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign * (1.0 + math.log(count))
        return vector
