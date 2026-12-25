"""Orchestrator: routes a question to an agent, verifies the result, and records telemetry."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter

from codebase_rag.agents.base import Agent, AgentContext, Source, TraceStep
from codebase_rag.agents.router import Intent, IntentRouter
from codebase_rag.agents.verifier import GroundingVerifier
from codebase_rag.errors import RepoNotIndexedError
from codebase_rag.logging_setup import log_event
from codebase_rag.metrics import CHAT_LATENCY, CHAT_REQUESTS

_logger = logging.getLogger("codebase_rag.agents.orchestrator")


@dataclass(frozen=True)
class ChatAnswer:
    request_id: str
    repo_id: str
    intent: Intent
    agent: str
    answer: str
    sources: tuple[Source, ...]
    warnings: tuple[str, ...]
    grounded: bool
    latency_ms: float
    steps: tuple[TraceStep, ...]
    context: str = ""  # evidence the model saw; exposed to evals, not to API clients


class Orchestrator:
    def __init__(
        self,
        *,
        router: IntentRouter,
        agents: Mapping[Intent, Agent],
        verifier: GroundingVerifier,
    ) -> None:
        self._router = router
        self._agents = dict(agents)
        self._verifier = verifier

    def answer(
        self,
        *,
        question: str,
        repo_id: str,
        request_id: str,
        faq_id: str | None = None,
    ) -> ChatAnswer:
        started = perf_counter()
        route_started = perf_counter()
        decision = self._router.classify(question, faq_id=faq_id)
        route_step = TraceStep(
            name="route",
            duration_ms=round((perf_counter() - route_started) * 1000, 2),
            detail={"intent": decision.intent.value, "reason": decision.reason},
        )

        ctx = AgentContext(request_id=request_id, repo_id=repo_id, question=question, faq=decision.faq)
        agent = self._agents[decision.intent]
        try:
            result = agent.run(ctx)
        except RepoNotIndexedError:
            CHAT_REQUESTS.inc(intent=decision.intent.value, outcome="not_indexed")
            raise
        except Exception:
            CHAT_REQUESTS.inc(intent=decision.intent.value, outcome="error")
            log_event(
                _logger,
                "chat.failed",
                level=logging.ERROR,
                exc_info=True,
                intent=decision.intent.value,
                repo=repo_id,
            )
            raise

        verdict = self._verifier.verify(result)
        latency_ms = round((perf_counter() - started) * 1000, 2)
        warnings = tuple(dict.fromkeys([*result.warnings, *verdict.warnings]))

        CHAT_REQUESTS.inc(intent=decision.intent.value, outcome="ok")
        CHAT_LATENCY.observe(latency_ms / 1000, intent=decision.intent.value)
        log_event(
            _logger,
            "chat.completed",
            intent=decision.intent.value,
            agent=result.agent,
            repo=repo_id,
            sources=len(result.sources),
            grounded=verdict.grounded,
            warnings=list(warnings),
            latency_ms=latency_ms,
        )
        return ChatAnswer(
            request_id=request_id,
            repo_id=repo_id,
            intent=decision.intent,
            agent=result.agent,
            answer=result.answer,
            sources=tuple(result.sources),
            warnings=warnings,
            grounded=verdict.grounded,
            latency_ms=latency_ms,
            steps=(route_step, *result.steps),
            context=result.context,
        )
