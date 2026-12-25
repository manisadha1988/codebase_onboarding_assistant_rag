"""Shared agent types: context in, structured result out, with a per-step trace."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol

from codebase_rag.storage.faq_store import Faq


@dataclass(frozen=True)
class Source:
    sid: str  # citation id used in the answer, e.g. "S1"
    path: str
    start_line: int
    end_line: int
    score: float
    snippet: str


@dataclass(frozen=True)
class TraceStep:
    name: str
    duration_ms: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentContext:
    request_id: str
    repo_id: str
    question: str
    faq: Faq | None = None


@dataclass
class AgentResult:
    agent: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    steps: list[TraceStep] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    context: str = ""  # full evidence given to the model; used by evals, never sent to clients


class Agent(Protocol):
    name: str

    def run(self, ctx: AgentContext) -> AgentResult: ...


@contextmanager
def timed_step(steps: list[TraceStep], name: str) -> Iterator[dict[str, Any]]:
    """Record a named, timed step. Callers add details to the yielded dict."""
    detail: dict[str, Any] = {}
    started = perf_counter()
    try:
        yield detail
    finally:
        steps.append(
            TraceStep(name=name, duration_ms=round((perf_counter() - started) * 1000, 2), detail=detail)
        )
