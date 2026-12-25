"""Repository sources: where code comes from."""

from codebase_rag.sources.base import FileRef, RepoSource
from codebase_rag.sources.filters import FileFilter
from codebase_rag.sources.github import GitHubSource
from codebase_rag.sources.local import LocalSource
from codebase_rag.sources.spec import GitHubRepoSpec, parse_github_repo

__all__ = [
    "FileFilter",
    "FileRef",
    "GitHubRepoSpec",
    "GitHubSource",
    "LocalSource",
    "RepoSource",
    "parse_github_repo",
]
