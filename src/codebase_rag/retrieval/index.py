"""In-memory, per-repository search index: vectors plus a BM25 lexical index."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from codebase_rag.retrieval.bm25 import BM25Index


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class RepoIndex:
    repo_id: str
    version: int
    chunks: tuple[IndexedChunk, ...]
    vectors: np.ndarray  # shape (n, d), L2-normalised rows
    bm25: BM25Index
    paths: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.chunks)

    @classmethod
    def empty(cls, repo_id: str, version: int = 0) -> RepoIndex:
        return cls(
            repo_id=repo_id,
            version=version,
            chunks=(),
            vectors=np.zeros((0, 0), dtype=np.float32),
            bm25=BM25Index([]),
            paths=(),
        )
