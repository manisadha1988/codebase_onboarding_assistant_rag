"""Ingestion pipeline: list -> filter -> diff -> chunk -> embed -> persist.

Incremental by design. Files whose blob SHA is unchanged are skipped, deleted files are
pruned, and progress is committed every ``files_per_commit`` files so a crash never loses
completed work. Per-file read failures are recorded and do not abort the run.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from codebase_rag.embeddings.base import Embedder
from codebase_rag.errors import RagError
from codebase_rag.ingestion.chunker import TextChunk, chunk_text
from codebase_rag.logging_setup import log_event
from codebase_rag.sources.base import FileRef, RepoSource
from codebase_rag.sources.filters import FileFilter
from codebase_rag.storage.chunk_store import ChunkRow, ChunkStore, FileWrite

_logger = logging.getLogger("codebase_rag.ingestion")
_BINARY_SNIFF_BYTES = 8000


@dataclass
class IngestStats:
    repo_id: str
    full_reindex: bool = False
    files_discovered: int = 0
    files_indexed: int = 0
    files_unchanged: int = 0
    files_removed: int = 0
    chunks_written: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "full_reindex": self.full_reindex,
            "files_discovered": self.files_discovered,
            "files_indexed": self.files_indexed,
            "files_unchanged": self.files_unchanged,
            "files_removed": self.files_removed,
            "chunks_written": self.chunks_written,
            "skipped": dict(self.skipped),
            "errors": self.errors[:50],
            "duration_s": self.duration_s,
        }


class IngestionService:
    def __init__(
        self,
        *,
        store: ChunkStore,
        embedder: Embedder,
        file_filter: FileFilter,
        chunk_max_chars: int,
        chunk_overlap_lines: int,
        files_per_commit: int,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._filter = file_filter
        self._chunk_max_chars = chunk_max_chars
        self._overlap = chunk_overlap_lines
        self._files_per_commit = files_per_commit

    def run(self, source: RepoSource) -> IngestStats:
        started = time.monotonic()
        repo_id = source.repo_id
        stats = IngestStats(repo_id=repo_id)
        stats.full_reindex = self._store.prepare_repo(repo_id, self._embedder.fingerprint)

        refs = source.list_files()
        stats.files_discovered = len(refs)
        accepted: list[FileRef] = []
        for ref in refs:
            reason = self._filter.skip_reason(ref)
            if reason is None:
                accepted.append(ref)
            else:
                stats.skipped[reason] += 1

        known = self._store.file_shas(repo_id)
        removed = sorted(set(known) - {ref.path for ref in accepted})
        if removed:
            self._store.delete_files(repo_id, removed)
            stats.files_removed = len(removed)

        changed = [ref for ref in accepted if known.get(ref.path) != ref.sha]
        stats.files_unchanged = len(accepted) - len(changed)

        for batch in _batched(changed, self._files_per_commit):
            self._index_batch(source, batch, stats)

        stats.duration_s = round(time.monotonic() - started, 3)
        log_event(_logger, "ingest.completed", **stats.to_dict())
        return stats

    def _index_batch(self, source: RepoSource, batch: Sequence[FileRef], stats: IngestStats) -> None:
        prepared: list[tuple[FileRef, list[TextChunk]]] = []
        for ref in batch:
            try:
                raw = source.read_file(ref)
            except RagError as exc:
                stats.errors.append(f"{ref.path}: {exc.message}")
                continue
            if b"\x00" in raw[:_BINARY_SNIFF_BYTES]:
                stats.skipped["binary"] += 1
                prepared.append((ref, []))  # record the sha so it is not re-fetched every run
                continue
            text = raw.decode("utf-8", errors="replace")
            chunks = chunk_text(text, max_chars=self._chunk_max_chars, overlap_lines=self._overlap)
            prepared.append((ref, chunks))

        flat_inputs = [f"{ref.path}\n{chunk.text}" for ref, chunks in prepared for chunk in chunks]
        vectors = self._embedder.embed_documents(flat_inputs)

        writes: list[FileWrite] = []
        cursor = 0
        for ref, chunks in prepared:
            rows: list[ChunkRow] = []
            for chunk in chunks:
                rows.append(
                    ChunkRow(
                        chunk_id=_chunk_id(source.repo_id, ref.path, chunk),
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        text=chunk.text,
                        vector=vectors[cursor],
                    )
                )
                cursor += 1
            writes.append(FileWrite(path=ref.path, sha=ref.sha, size=ref.size, chunks=tuple(rows)))

        self._store.replace_files(source.repo_id, writes)
        stats.files_indexed += len(writes)
        stats.chunks_written += cursor


def _batched(items: Sequence[FileRef], size: int) -> Iterator[Sequence[FileRef]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _chunk_id(repo_id: str, path: str, chunk: TextChunk) -> str:
    payload = f"{repo_id}|{path}|{chunk.start_line}|{chunk.end_line}|{chunk.text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
