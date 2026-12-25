"""Retrieval-augmented answering agent.

One class serves two roles, configured differently by the composition root:
  * code_qa  - focused questions about specific behaviour
  * overview - orientation questions, with boosted README/manifest files and a repo tree

If the LLM is not configured or fails, the agent degrades to an extractive answer that lists
the cited code locations, so users always get something useful and the failure is visible
in the response warnings and metrics.
"""

from __future__ import annotations

import logging

from codebase_rag.agents.base import AgentContext, AgentResult, Source, TraceStep, timed_step
from codebase_rag.errors import LLMError
from codebase_rag.llm.base import LLMClient
from codebase_rag.logging_setup import log_event
from codebase_rag.prompts import NO_CONTEXT_ANSWER, build_context_block, build_user_prompt, repo_tree
from codebase_rag.retrieval.hybrid import PathBoost, SearchHit
from codebase_rag.retrieval.provider import RetrieverProvider

_logger = logging.getLogger("codebase_rag.agents.code_qa")
_SNIPPET_CHARS = 400


class CodeQAAgent:
    def __init__(
        self,
        *,
        name: str,
        retrievers: RetrieverProvider,
        llm: LLMClient | None,
        system_prompt: str,
        top_k: int,
        max_context_chars: int,
        query_suffix: str = "",
        path_boost: PathBoost | None = None,
        include_tree: bool = False,
    ) -> None:
        self.name = name
        self._retrievers = retrievers
        self._llm = llm
        self._system_prompt = system_prompt
        self._top_k = top_k
        self._max_chars = max_context_chars
        self._query_suffix = query_suffix
        self._boost = path_boost
        self._include_tree = include_tree

    def run(self, ctx: AgentContext) -> AgentResult:
        steps: list[TraceStep] = []
        warnings: list[str] = []

        with timed_step(steps, "retrieve") as detail:
            retriever = self._retrievers.for_repo(ctx.repo_id)
            query = f"{ctx.question} {self._query_suffix}".strip()
            hits = retriever.search(query, top_k=self._top_k, boost=self._boost)
            detail["hits"] = len(hits)

        if not hits:
            warnings.append("no_context")
            return AgentResult(self.name, NO_CONTEXT_ANSWER, [], steps, warnings)

        with timed_step(steps, "assemble_context") as detail:
            context, used = build_context_block(hits, self._max_chars)
            detail["sources"] = len(used)
        sources = [_to_source(sid, hit) for sid, hit in used]

        tree = repo_tree(retriever.index.paths) if self._include_tree else None
        prompt = build_user_prompt(ctx.question, context, tree=tree)
        answer = self._generate(ctx, prompt, sources, steps, warnings)
        return AgentResult(self.name, answer, sources, steps, warnings, context=context)

    def _generate(
        self,
        ctx: AgentContext,
        prompt: str,
        sources: list[Source],
        steps: list[TraceStep],
        warnings: list[str],
    ) -> str:
        if self._llm is None:
            with timed_step(steps, "extractive_answer"):
                return extractive_answer(sources)

        with timed_step(steps, "llm") as detail:
            system = self._system_prompt.format(repo_id=ctx.repo_id)
            try:
                response = self._llm.complete(system=system, user=prompt)
            except LLMError as exc:
                detail["error"] = exc.message[:200]
                warnings.append("llm_fallback")
                log_event(
                    _logger,
                    "agent.llm_fallback",
                    level=logging.WARNING,
                    agent=self.name,
                    error=exc.message[:200],
                )
            else:
                detail.update(
                    model=response.model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                )
                return response.text

        with timed_step(steps, "extractive_answer"):
            return extractive_answer(sources)


def extractive_answer(sources: list[Source]) -> str:
    lines = ["Here are the most relevant code locations for your question:", ""]
    for source in sources:
        lines.append(
            f"- [{source.sid}] `{source.path}` (lines {source.start_line}-{source.end_line}): "
            f"{_first_meaningful_line(source.snippet)}"
        )
    lines += [
        "",
        "No synthesized answer is available. Open the cited locations to follow the flow, "
        'or configure `llm.provider = "openai"` with `OPENAI_API_KEY`.',
    ]
    return "\n".join(lines)


def _first_meaningful_line(snippet: str) -> str:
    """First line that contains a word, so bare punctuation like ``),`` is skipped."""
    for line in snippet.splitlines():
        stripped = line.strip()
        if any(ch.isalnum() for ch in stripped):
            return stripped[:160]
    return ""


def _to_source(sid: str, hit: SearchHit) -> Source:
    return Source(
        sid=sid,
        path=hit.path,
        start_line=hit.start_line,
        end_line=hit.end_line,
        score=hit.score,
        snippet=hit.text[:_SNIPPET_CHARS],
    )
