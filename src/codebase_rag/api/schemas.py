"""Request validation models and response serialisers for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from codebase_rag.agents import ChatAnswer
from codebase_rag.storage.chunk_store import RepoSummary
from codebase_rag.storage.faq_store import Faq
from codebase_rag.storage.run_store import RunRecord

REPO_ID_PATTERN = r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=2000)
    repo_id: str = Field(min_length=3, max_length=200, pattern=REPO_ID_PATTERN)
    faq_id: str | None = Field(default=None, max_length=64)

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 3:
            raise ValueError("question must contain at least 3 non-space characters")
        return stripped


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo: str = Field(min_length=3, max_length=300)
    ref: str | None = Field(default=None, max_length=200)


def chat_payload(answer: ChatAnswer) -> dict[str, Any]:
    return {
        "request_id": answer.request_id,
        "repo_id": answer.repo_id,
        "intent": answer.intent.value,
        "agent": answer.agent,
        "answer": answer.answer,
        "grounded": answer.grounded,
        "warnings": list(answer.warnings),
        "latency_ms": answer.latency_ms,
        "sources": [
            {
                "id": source.sid,
                "path": source.path,
                "start_line": source.start_line,
                "end_line": source.end_line,
                "score": source.score,
                "snippet": source.snippet,
            }
            for source in answer.sources
        ],
        "trace": [
            {"step": step.name, "duration_ms": step.duration_ms, "detail": step.detail}
            for step in answer.steps
        ],
    }


def faq_payload(faq: Faq) -> dict[str, Any]:
    return {"id": faq.faq_id, "question": faq.question, "category": faq.category}


def repo_payload(repo: RepoSummary) -> dict[str, Any]:
    return {
        "repo_id": repo.repo_id,
        "files": repo.file_count,
        "chunks": repo.chunk_count,
        "version": repo.version,
        "updated_at": repo.updated_at,
    }


def run_payload(run: RunRecord) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "repo_id": run.repo_id,
        "status": run.status,
        "created_at": run.created_at,
        "finished_at": run.finished_at,
        "stats": run.stats,
        "error": run.error,
    }
