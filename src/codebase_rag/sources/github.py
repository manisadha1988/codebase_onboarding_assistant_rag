"""GitHub REST API source.

Uses the Git Trees API for a single listing call and the Blobs API for content, so the
blob SHA doubles as a change detector for incremental ingestion.
"""

from __future__ import annotations

import base64
import logging
from urllib.parse import quote

from codebase_rag.errors import SourceError
from codebase_rag.http_client import JsonHttpClient
from codebase_rag.logging_setup import log_event
from codebase_rag.sources.base import FileRef, RepoSource

_logger = logging.getLogger("codebase_rag.sources.github")
_API_VERSION = "2022-11-28"


class GitHubSource(RepoSource):
    def __init__(
        self,
        owner: str,
        name: str,
        *,
        http: JsonHttpClient,
        api_base_url: str = "https://api.github.com",
        token: str | None = None,
        ref: str | None = None,
    ) -> None:
        self.owner = owner
        self.name = name
        self.repo_id = f"{owner}/{name}"
        self._http = http
        self._api = api_base_url.rstrip("/")
        self._token = token
        self._ref = ref

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": _API_VERSION}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    @property
    def _repo_url(self) -> str:
        return f"{self._api}/repos/{self.owner}/{self.name}"

    def resolve_ref(self) -> str:
        if self._ref:
            return self._ref
        meta = self._http.request_json("GET", self._repo_url, headers=self._headers())
        default_branch = meta.get("default_branch") if isinstance(meta, dict) else None
        if not default_branch:
            raise SourceError(f"could not determine default branch for {self.repo_id}")
        self._ref = str(default_branch)
        return self._ref

    def list_files(self) -> list[FileRef]:
        ref = self.resolve_ref()
        tree = self._http.request_json(
            "GET",
            f"{self._repo_url}/git/trees/{quote(ref, safe='')}?recursive=1",
            headers=self._headers(),
        )
        if tree.get("truncated"):
            # GitHub truncates very large trees; surface it rather than silently indexing less.
            log_event(_logger, "github.tree_truncated", level=logging.WARNING, repo=self.repo_id, ref=ref)
        return [
            FileRef(path=entry["path"], sha=entry["sha"], size=int(entry.get("size", 0)))
            for entry in tree.get("tree", [])
            if entry.get("type") == "blob"
        ]

    def read_file(self, ref: FileRef) -> bytes:
        blob = self._http.request_json(
            "GET", f"{self._repo_url}/git/blobs/{ref.sha}", headers=self._headers()
        )
        if blob.get("encoding") != "base64" or "content" not in blob:
            raise SourceError(f"unexpected blob encoding for {ref.path}")
        return base64.b64decode(blob["content"])
