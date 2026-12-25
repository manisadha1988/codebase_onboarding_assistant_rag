"""Builds per-repository retrievers and path-priority boosts."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import PurePosixPath

from codebase_rag.embeddings.base import Embedder
from codebase_rag.errors import RepoNotIndexedError
from codebase_rag.retrieval.hybrid import HybridRetriever
from codebase_rag.storage.chunk_store import ChunkStore


class RetrieverProvider:
    def __init__(
        self,
        chunk_store: ChunkStore,
        embedder: Embedder,
        *,
        candidate_k: int,
        rrf_k: int,
    ) -> None:
        self._store = chunk_store
        self._embedder = embedder
        self._candidate_k = candidate_k
        self._rrf_k = rrf_k

    def for_repo(self, repo_id: str) -> HybridRetriever:
        index = self._store.load_index(repo_id)
        if index.size == 0:
            raise RepoNotIndexedError(f"{repo_id} has no indexed content; run ingestion first")
        return HybridRetriever(index, self._embedder, candidate_k=self._candidate_k, rrf_k=self._rrf_k)


def priority_boost(
    priority_names: Iterable[str],
    *,
    file_boost: float = 1.5,
    top_level_boost: float = 1.2,
) -> Callable[[str], float]:
    """Boost orientation files (README, manifests) and top-level files for overview questions."""
    names = frozenset(priority_names)

    def boost(path: str) -> float:
        pure = PurePosixPath(path)
        score = 1.0
        if pure.name in names or pure.name.lower().startswith("readme"):
            score *= file_boost
        if len(pure.parts) == 1:
            score *= top_level_boost
        return score

    return boost
