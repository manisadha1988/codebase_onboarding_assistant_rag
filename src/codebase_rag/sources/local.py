"""Local directory source, for offline use, tests, and evals.

File identity uses the same formula as git blob SHAs, so incremental ingestion behaves
identically for local checkouts and GitHub repositories.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable
from pathlib import Path

from codebase_rag.errors import SourceError
from codebase_rag.sources.base import FileRef, RepoSource


class LocalSource(RepoSource):
    def __init__(
        self,
        root: str | Path,
        *,
        repo_id: str | None = None,
        prune_dirs: Iterable[str] = (),
        max_hash_bytes: int = 5_000_000,
    ) -> None:
        self._root = Path(root).resolve()
        if not self._root.is_dir():
            raise SourceError(f"not a directory: {root}")
        self.repo_id = repo_id or f"local/{self._root.name}"
        self._prune = frozenset(prune_dirs)
        self._max_hash_bytes = max_hash_bytes

    def list_files(self) -> list[FileRef]:
        refs: list[FileRef] = []
        for dirpath, dirnames, filenames in os.walk(self._root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in self._prune)
            for name in sorted(filenames):
                full = Path(dirpath) / name
                if full.is_symlink():
                    continue  # never follow links out of the repository
                rel = full.relative_to(self._root).as_posix()
                size = full.stat().st_size
                if size > self._max_hash_bytes:
                    # Too large to index anyway; identify it by size and mtime instead of reading it.
                    sha = f"large:{size}:{full.stat().st_mtime_ns}"
                else:
                    sha = _blob_sha(full.read_bytes())
                refs.append(FileRef(path=rel, sha=sha, size=size))
        return refs

    def read_file(self, ref: FileRef) -> bytes:
        target = (self._root / ref.path).resolve()
        if not target.is_relative_to(self._root):
            raise SourceError(f"path escapes repository root: {ref.path}")
        return target.read_bytes()


def _blob_sha(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
