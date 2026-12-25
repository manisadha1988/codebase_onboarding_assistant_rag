"""Verifier agent: checks an answer against the evidence it was given.

It is deliberately deterministic. It catches the failure modes that matter most for a code
assistant: citing a source that was never provided, and naming a file that was never
retrieved. Both make an answer ungrounded. An answer that cites nothing when sources exist is
flagged as a warning but does not fail grounding on its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from codebase_rag.agents.base import AgentResult

_CITATION = re.compile(r"\[(S\d+)\]")
_FILE_MENTION = re.compile(
    r"`?([\w][\w\-./]*\.(?:py|md|rst|txt|toml|yaml|yml|json|js|jsx|ts|tsx|go|java|kt|rs|rb|"
    r"php|cs|sql|sh|html|css|cfg|ini))`?"
)


@dataclass(frozen=True)
class Verdict:
    grounded: bool
    warnings: tuple[str, ...]


class GroundingVerifier:
    name = "verifier"

    def verify(self, result: AgentResult) -> Verdict:
        if not result.sources:
            # Nothing was retrieved, so the answer can only be a refusal or a FAQ answer.
            return Verdict(grounded=True, warnings=())

        warnings: list[str] = []
        source_ids = {source.sid for source in result.sources}

        cited = set(_CITATION.findall(result.answer))
        unknown = cited - source_ids
        if unknown:
            warnings.append(f"unknown_citations:{','.join(sorted(unknown))}")
        if not cited:
            warnings.append("uncited_answer")

        # A file may be named because it is a cited source, or because it appears in the
        # evidence the model received (e.g. a README that links to it). Naming anything else
        # is an invented claim.
        mentioned = {match.group(1) for match in _FILE_MENTION.finditer(result.answer)}
        unsupported = sorted(path for path in mentioned if not _is_supported(path, result))
        if unsupported:
            warnings.append(f"unsupported_paths:{','.join(unsupported[:5])}")

        grounded = not unknown and not unsupported
        return Verdict(grounded=grounded, warnings=tuple(warnings))


def _is_supported(path: str, result: AgentResult) -> bool:
    for source in result.sources:
        if path == source.path or source.path.endswith("/" + path):
            return True
    return path in result.context
