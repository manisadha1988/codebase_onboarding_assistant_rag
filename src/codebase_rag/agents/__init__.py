"""Agents: a router, specialist answerers, a verifier, and an orchestrator that composes them."""

from codebase_rag.agents.base import Agent, AgentContext, AgentResult, Source, TraceStep
from codebase_rag.agents.code_qa import CodeQAAgent, extractive_answer
from codebase_rag.agents.faq import FaqAgent
from codebase_rag.agents.orchestrator import ChatAnswer, Orchestrator
from codebase_rag.agents.router import Intent, IntentRouter, RoutingDecision
from codebase_rag.agents.verifier import GroundingVerifier, Verdict

__all__ = [
    "Agent",
    "AgentContext",
    "AgentResult",
    "ChatAnswer",
    "CodeQAAgent",
    "FaqAgent",
    "GroundingVerifier",
    "Intent",
    "IntentRouter",
    "Orchestrator",
    "RoutingDecision",
    "Source",
    "TraceStep",
    "Verdict",
    "extractive_answer",
]
