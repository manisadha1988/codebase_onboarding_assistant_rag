"""Hybrid retrieval: dense vectors and BM25 fused with reciprocal-rank fusion (RRF).

RRF needs no score calibration between the two retrievers, which is why it is the
default fusion method: a chunk ranked well by either retriever, or moderately by both,
rises to the top.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from codebase_rag.embeddings.base import Embedder
from codebase_rag.retrieval.index import RepoIndex
from codebase_rag.retrieval.tokenize import tokenize

PathBoost = Callable[[str], float]


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    text: str
    score: float
    vector_rank: int | None
    lexical_rank: int | None


class HybridRetriever:
    def __init__(
        self,
        index: RepoIndex,
        embedder: Embedder,
        *,
        candidate_k: int = 24,
        rrf_k: int = 60,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._candidate_k = candidate_k
        self._rrf_k = rrf_k

    @property
    def index(self) -> RepoIndex:
        return self._index

    def search(self, query: str, *, top_k: int = 6, boost: PathBoost | None = None) -> list[SearchHit]:
        index = self._index
        if index.size == 0 or not query.strip():
            return []

        query_vector = self._embedder.embed_query(query)
        vector_scores = index.vectors @ query_vector
        vector_order = _top_indices(vector_scores, self._candidate_k, positive_only=False)

        lexical_scores = index.bm25.scores(tokenize(query))
        lexical_order = _top_indices(lexical_scores, self._candidate_k, positive_only=True)

        fused: dict[int, float] = defaultdict(float)
        vector_rank: dict[int, int] = {}
        lexical_rank: dict[int, int] = {}
        for rank, idx in enumerate(vector_order, start=1):
            fused[idx] += 1.0 / (self._rrf_k + rank)
            vector_rank[idx] = rank
        for rank, idx in enumerate(lexical_order, start=1):
            fused[idx] += 1.0 / (self._rrf_k + rank)
            lexical_rank[idx] = rank

        if boost is not None:
            for idx in fused:
                fused[idx] *= boost(index.chunks[idx].path)

        ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        hits: list[SearchHit] = []
        for idx, score in ranked:
            chunk = index.chunks[idx]
            hits.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    path=chunk.path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    text=chunk.text,
                    score=round(score, 6),
                    vector_rank=vector_rank.get(idx),
                    lexical_rank=lexical_rank.get(idx),
                )
            )
        return hits


def _top_indices(scores: np.ndarray, k: int, *, positive_only: bool) -> list[int]:
    if scores.size == 0:
        return []
    k = min(k, scores.size)
    candidates = np.argpartition(-scores, k - 1)[:k]
    ordered = candidates[np.argsort(-scores[candidates], kind="stable")]
    result = [int(i) for i in ordered]
    if positive_only:
        result = [i for i in result if scores[i] > 0]
    return result
