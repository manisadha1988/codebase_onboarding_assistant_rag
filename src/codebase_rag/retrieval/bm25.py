"""Okapi BM25 over an in-memory inverted index."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np


class BM25Index:
    def __init__(self, documents: Sequence[Sequence[str]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._size = len(documents)
        lengths = np.array([len(doc) for doc in documents], dtype=np.float32)
        self._doc_lengths = lengths
        self._avg_length = float(lengths.mean()) if self._size else 0.0

        postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        for doc_id, doc in enumerate(documents):
            for term, freq in Counter(doc).items():
                ids, freqs = postings[term]
                ids.append(doc_id)
                freqs.append(freq)

        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._idf: dict[str, float] = {}
        for term, (ids, freqs) in postings.items():
            df = len(ids)
            self._postings[term] = (np.asarray(ids, dtype=np.int64), np.asarray(freqs, dtype=np.float32))
            self._idf[term] = math.log(1.0 + (self._size - df + 0.5) / (df + 0.5))

    @property
    def size(self) -> int:
        return self._size

    def scores(self, query_terms: Sequence[str]) -> np.ndarray:
        result = np.zeros(self._size, dtype=np.float32)
        if self._size == 0 or self._avg_length == 0:
            return result
        for term in set(query_terms):
            entry = self._postings.get(term)
            if entry is None:
                continue
            doc_ids, freqs = entry
            norm = self._k1 * (1.0 - self._b + self._b * self._doc_lengths[doc_ids] / self._avg_length)
            result[doc_ids] += np.float32(self._idf[term]) * freqs * (self._k1 + 1.0) / (freqs + norm)
        return result
