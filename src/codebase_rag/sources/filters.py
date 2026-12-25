"""Decides which files are worth indexing. Pure functions, no I/O."""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import PurePosixPath

from codebase_rag.config import IngestionSettings
from codebase_rag.sources.base import FileRef


@dataclass(frozen=True)
class FileFilter:
    include_extensions: frozenset[str]
    include_filenames: frozenset[str]
    exclude_dirs: frozenset[str]
    exclude_globs: tuple[str, ...]
    max_bytes: int

    @classmethod
    def from_settings(cls, settings: IngestionSettings) -> FileFilter:
        return cls(
            include_extensions=frozenset(ext.lower() for ext in settings.include_extensions),
            include_filenames=frozenset(settings.include_filenames),
            exclude_dirs=frozenset(settings.exclude_dirs),
            exclude_globs=tuple(settings.exclude_globs),
            max_bytes=settings.max_file_bytes,
        )

    def skip_reason(self, ref: FileRef) -> str | None:
        """Return why a file is skipped, or ``None`` if it should be indexed."""
        pure = PurePosixPath(ref.path)
        if any(part in self.exclude_dirs for part in pure.parts[:-1]):
            return "excluded_dir"
        name = pure.name
        if any(fnmatch.fnmatch(name, pattern) for pattern in self.exclude_globs):
            return "excluded_glob"
        if name not in self.include_filenames and pure.suffix.lower() not in self.include_extensions:
            return "unsupported_type"
        if ref.size > self.max_bytes:
            return "too_large"
        return None
