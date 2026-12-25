"""Parsing of user-supplied repository references."""

from __future__ import annotations

import re
from dataclasses import dataclass

_GITHUB_RE = re.compile(
    r"^(?:https?://github\.com/)?"
    r"(?P<owner>[A-Za-z0-9_.-]+)/"
    r"(?P<name>[A-Za-z0-9_.-]+?)(?:\.git)?"
    r"(?:/tree/(?P<ref>[^\s]+?))?/?$"
)
_REF_RE = re.compile(r"^[A-Za-z0-9._/-]{1,200}$")


@dataclass(frozen=True)
class GitHubRepoSpec:
    owner: str
    name: str
    ref: str | None = None

    @property
    def repo_id(self) -> str:
        return f"{self.owner}/{self.name}"


def parse_github_repo(value: str, ref: str | None = None) -> GitHubRepoSpec:
    """Accept ``owner/name``, a github.com URL, or a ``/tree/<branch>`` URL.

    Raises ``ValueError`` for anything else so the API can return a 422.
    """
    match = _GITHUB_RE.match(value.strip())
    if not match:
        raise ValueError("expected 'owner/name' or a https://github.com/owner/name URL")
    chosen_ref = ref or match.group("ref")
    if chosen_ref is not None and not _REF_RE.match(chosen_ref):
        raise ValueError("invalid git ref")
    return GitHubRepoSpec(owner=match.group("owner"), name=match.group("name"), ref=chosen_ref)
