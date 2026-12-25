"""Repository source abstraction.

Any code host (GitHub, GitLab, a local checkout, an S3 bucket of exports) plugs in by
implementing ``RepoSource``. The ingestion pipeline depends only on this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class FileRef:
    path: str  # POSIX path relative to the repository root
    sha: str  # content identity (git blob SHA); changes iff the content changes
    size: int  # bytes


class RepoSource(ABC):
    repo_id: str

    @abstractmethod
    def list_files(self) -> list[FileRef]:
        """Return every file in the snapshot. Filtering happens downstream."""

    @abstractmethod
    def read_file(self, ref: FileRef) -> bytes:
        """Return the raw bytes of one file."""
