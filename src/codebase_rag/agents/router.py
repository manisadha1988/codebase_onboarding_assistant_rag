"""Intent routing: decides which specialist agent should handle a question.

Order of precedence:
  1. An explicit FAQ id from the UI (the user picked a preloaded question)
  2. A close match to a preloaded FAQ question
  3. Orientation questions ("overview", "architecture", "where do I start")
  4. Everything else is a code question

The router is deterministic and free. It is a single method, so swapping in an LLM
classifier later does not touch the agents or the API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from codebase_rag.errors import NotFoundError
from codebase_rag.storage.faq_store import Faq, FaqStore


class Intent(StrEnum):
    FAQ = "faq"
    OVERVIEW = "overview"
    CODE_QUESTION = "code_question"


@dataclass(frozen=True)
class RoutingDecision:
    intent: Intent
    reason: str
    faq: Faq | None = None


_OVERVIEW_PATTERN = re.compile(
    r"\b(overview|architecture|structure|layout|big picture|getting started|"
    r"where (?:do|should) i (?:start|begin)|what (?:does|is) (?:this|the) "
    r"(?:repo|repository|project|codebase)|entry ?points?|tech stack|high[- ]level)\b",
    re.IGNORECASE,
)


class IntentRouter:
    def __init__(self, faq_store: FaqStore, *, match_threshold: float) -> None:
        self._faqs = faq_store
        self._threshold = match_threshold

    def classify(self, question: str, *, faq_id: str | None = None) -> RoutingDecision:
        if faq_id is not None:
            faq = self._faqs.get(faq_id)
            if faq is None:
                raise NotFoundError(f"unknown FAQ id {faq_id}")
            return RoutingDecision(Intent.FAQ, "explicit_faq", faq)

        match = self._faqs.best_match(question, threshold=self._threshold)
        if match is not None:
            faq, score = match
            return RoutingDecision(Intent.FAQ, f"faq_match:{score:.2f}", faq)

        if _OVERVIEW_PATTERN.search(question):
            return RoutingDecision(Intent.OVERVIEW, "keyword")

        return RoutingDecision(Intent.CODE_QUESTION, "default")
