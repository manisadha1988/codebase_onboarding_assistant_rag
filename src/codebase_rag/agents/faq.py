"""FAQ agent: answers from the curated FAQ table with no retrieval and no LLM call.

Preloaded answers are reviewed by people, so they are returned verbatim. That keeps latency
near zero and cost at zero, and makes FAQ answers deterministic for evals.
"""

from __future__ import annotations

from codebase_rag.agents.base import AgentContext, AgentResult, TraceStep, timed_step


class FaqAgent:
    name = "faq"

    def run(self, ctx: AgentContext) -> AgentResult:
        steps: list[TraceStep] = []
        with timed_step(steps, "faq_lookup") as detail:
            detail["faq_id"] = ctx.faq.faq_id if ctx.faq else None
        if ctx.faq is None:
            return AgentResult(self.name, "That FAQ is no longer available.", [], steps, ["faq_missing"])
        return AgentResult(self.name, ctx.faq.answer, [], steps, [])
