"""Persistence for repositories, file manifests, and embedded chunks.

Writes are transactional per batch of files, so an interrupted ingestion resumes from the
last committed batch. Every write bumps the repo's ``version``, which invalidates the
in-memory index cache used at query time.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from codebase_rag.retrieval.bm25 import BM25Index
from codebase_rag.retrieval.index import IndexedChunk, RepoIndex
from codebase_rag.retrieval.tokenize import tokenize
from codebase_rag.storage.database import Database


@dataclass(frozen=True)
class ChunkRow:
    chunk_id: str
    start_line: int
    end_line: int
    text: str
    vector: np.ndarray


@dataclass(frozen=True)
class FileWrite:
    path: str
    sha: str
    size: int
    chunks: tuple[ChunkRow, ...]


@dataclass(frozen=True)
class RepoSummary:
    repo_id: str
    fingerprint: str
    version: int
    file_count: int
    chunk_count: int
    updated_at: str


class ChunkStore:
    def __init__(self, db: Database) -> None:
        self._db = db
        self._cache: dict[str, RepoIndex] = {}
        self._lock = threading.Lock()

    def prepare_repo(self, repo_id: str, fingerprint: str) -> bool:
        """Register the repo. Returns True if the embedding fingerprint changed and content was cleared."""
        now = _now()
        with self._db.connect() as conn:
            row = conn.execute("SELECT fingerprint FROM repos WHERE repo_id = ?", (repo_id,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO repos (repo_id, fingerprint, version, updated_at) VALUES (?, ?, 0, ?)",
                    (repo_id, fingerprint, now),
                )
                return False
            if row["fingerprint"] == fingerprint:
                return False
            conn.execute("DELETE FROM chunks WHERE repo_id = ?", (repo_id,))
            conn.execute("DELETE FROM files WHERE repo_id = ?", (repo_id,))
            conn.execute(
                "UPDATE repos SET fingerprint = ?, version = version + 1, updated_at = ? WHERE repo_id = ?",
                (fingerprint, now, repo_id),
            )
            return True

    def file_shas(self, repo_id: str) -> dict[str, str]:
        with self._db.connect() as conn:
            rows = conn.execute("SELECT path, sha FROM files WHERE repo_id = ?", (repo_id,)).fetchall()
        return {row["path"]: row["sha"] for row in rows}

    def delete_files(self, repo_id: str, paths: Sequence[str]) -> None:
        if not paths:
            return
        with self._db.connect() as conn:
            conn.executemany(
                "DELETE FROM chunks WHERE repo_id = ? AND path = ?", [(repo_id, p) for p in paths]
            )
            conn.executemany(
                "DELETE FROM files WHERE repo_id = ? AND path = ?", [(repo_id, p) for p in paths]
            )
            _bump_version(conn, repo_id)

    def replace_files(self, repo_id: str, files: Sequence[FileWrite]) -> None:
        if not files:
            return
        with self._db.connect() as conn:
            for file in files:
                conn.execute("DELETE FROM chunks WHERE repo_id = ? AND path = ?", (repo_id, file.path))
                conn.execute(
                    "INSERT OR REPLACE INTO files (repo_id, path, sha, size, chunk_count) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (repo_id, file.path, file.sha, file.size, len(file.chunks)),
                )
                conn.executemany(
                    "INSERT INTO chunks (chunk_id, repo_id, path, start_line, end_line, text, embedding) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            chunk.chunk_id,
                            repo_id,
                            file.path,
                            chunk.start_line,
                            chunk.end_line,
                            chunk.text,
                            np.asarray(chunk.vector, dtype=np.float32).tobytes(),
                        )
                        for chunk in file.chunks
                    ],
                )
            _bump_version(conn, repo_id)

    def has_repo(self, repo_id: str) -> bool:
        with self._db.connect() as conn:
            return conn.execute("SELECT 1 FROM repos WHERE repo_id = ?", (repo_id,)).fetchone() is not None

    def list_repos(self) -> list[RepoSummary]:
        query = """
            SELECT r.repo_id, r.fingerprint, r.version, r.updated_at,
                   (SELECT COUNT(*) FROM files f WHERE f.repo_id = r.repo_id) AS file_count,
                   (SELECT COUNT(*) FROM chunks c WHERE c.repo_id = r.repo_id) AS chunk_count
            FROM repos r ORDER BY r.repo_id
        """
        with self._db.connect() as conn:
            rows = conn.execute(query).fetchall()
        return [
            RepoSummary(
                repo_id=row["repo_id"],
                fingerprint=row["fingerprint"],
                version=row["version"],
                file_count=row["file_count"],
                chunk_count=row["chunk_count"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def load_index(self, repo_id: str) -> RepoIndex:
        with self._db.connect() as conn:
            row = conn.execute("SELECT version FROM repos WHERE repo_id = ?", (repo_id,)).fetchone()
            if row is None:
                return RepoIndex.empty(repo_id)
            version = int(row["version"])
        with self._lock:
            cached = self._cache.get(repo_id)
        if cached is not None and cached.version == version:
            return cached

        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, path, start_line, end_line, text, embedding FROM chunks "
                "WHERE repo_id = ? ORDER BY path, start_line",
                (repo_id,),
            ).fetchall()
        index = _build_index(repo_id, version, rows)
        with self._lock:
            self._cache[repo_id] = index
        return index


def _build_index(repo_id: str, version: int, rows: Sequence[sqlite3.Row]) -> RepoIndex:
    if not rows:
        return RepoIndex.empty(repo_id, version)
    chunks = tuple(
        IndexedChunk(
            chunk_id=row["chunk_id"],
            path=row["path"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            text=row["text"],
        )
        for row in rows
    )
    vectors = np.vstack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
    bm25 = BM25Index([tokenize(f"{chunk.path}\n{chunk.text}") for chunk in chunks])
    paths = tuple(sorted({chunk.path for chunk in chunks}))
    return RepoIndex(
        repo_id=repo_id,
        version=version,
        chunks=chunks,
        vectors=vectors,
        bm25=bm25,
        paths=paths,
    )


def _bump_version(conn: sqlite3.Connection, repo_id: str) -> None:
    conn.execute(
        "UPDATE repos SET version = version + 1, updated_at = ? WHERE repo_id = ?",
        (_now(), repo_id),
    )


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")
