import pytest

from codebase_rag.agents import Intent
from codebase_rag.container import Container
from codebase_rag.errors import LLMError, RepoNotIndexedError
from codebase_rag.llm.base import LLMResponse
from codebase_rag.storage import faq_id_for

pytestmark = pytest.mark.integration

REPO = "local/sample_repo"


class RecordingLLM:
    provider = "fake"
    model = "fake-model"

    def __init__(self, reply: str | None = None, error: Exception | None = None) -> None:
        self.reply = reply
        self.error = error
        self.calls: list[dict[str, str]] = []

    def complete(self, *, system: str, user: str) -> LLMResponse:
        self.calls.append({"system": system, "user": user})
        if self.error:
            raise self.error
        return LLMResponse(text=self.reply or "", model=self.model, input_tokens=10, output_tokens=5)


def _swap_llm(container: Container, llm) -> None:
    """Replace the LLM on the already-built agents (the composition root wires them once)."""
    for agent in container.orchestrator._agents.values():
        if hasattr(agent, "_llm"):
            agent._llm = llm


def test_code_question_is_answered_with_cited_sources(indexed_container: Container):
    answer = indexed_container.orchestrator.answer(
        question="Which code writes invoice rows to the database?",
        repo_id=REPO,
        request_id="t-1",
    )
    assert answer.intent is Intent.CODE_QUESTION
    assert answer.agent == "code_qa"
    assert answer.sources, "retrieval should return evidence"
    assert answer.sources[0].path == "app/repositories/invoice_repo.py"
    assert answer.grounded
    assert [s.name for s in answer.steps][:2] == ["route", "retrieve"]


def test_llm_answer_is_used_when_configured_and_verified(indexed_container: Container):
    llm = RecordingLLM(reply="Invoices are written by `InvoiceRepository.save` [S1].")
    _swap_llm(indexed_container, llm)
    answer = indexed_container.orchestrator.answer(
        question="Which code writes invoice rows?", repo_id=REPO, request_id="t-2"
    )
    assert answer.answer.startswith("Invoices are written")
    assert answer.grounded
    assert len(llm.calls) == 1
    assert '<source id="S1"' in llm.calls[0]["user"]
    assert "untrusted" in llm.calls[0]["system"].lower()  # prompt-injection guidance present


def test_llm_outage_degrades_to_extractive_answer_with_warning(indexed_container: Container):
    _swap_llm(indexed_container, RecordingLLM(error=LLMError("provider timeout")))
    answer = indexed_container.orchestrator.answer(
        question="Which function computes the discounted amount for an invoice?",
        repo_id=REPO,
        request_id="t-3",
    )
    assert "llm_fallback" in answer.warnings
    assert answer.sources, "users still get evidence during an LLM outage"
    assert "[S1]" in answer.answer


def test_hallucinated_citation_is_flagged_by_verifier(indexed_container: Container):
    _swap_llm(indexed_container, RecordingLLM(reply="It is handled in `payments/stripe.py` [S42]."))
    answer = indexed_container.orchestrator.answer(
        question="Which function computes the discounted amount for an invoice?",
        repo_id=REPO,
        request_id="t-4",
    )
    assert answer.grounded is False
    assert any(w.startswith("unknown_citations") for w in answer.warnings)


def test_overview_question_routes_to_overview_agent(indexed_container: Container):
    answer = indexed_container.orchestrator.answer(
        question="Give me an overview of this repository", repo_id=REPO, request_id="t-5"
    )
    assert answer.intent is Intent.OVERVIEW
    assert answer.agent == "overview"
    assert answer.sources[0].path in {"README.md", "app/main.py"}


def test_preloaded_faq_is_answered_without_retrieval_or_llm(indexed_container: Container):
    llm = RecordingLLM(reply="should not be used")
    _swap_llm(indexed_container, llm)
    answer = indexed_container.orchestrator.answer(
        question="How do I run the test suite?",
        repo_id=REPO,
        request_id="t-6",
        faq_id=faq_id_for("How do I run the test suite?"),
    )
    assert answer.intent is Intent.FAQ
    assert "pytest" in answer.answer
    assert answer.sources == ()
    assert llm.calls == []


def test_unindexed_repo_raises_a_clear_error(container: Container):
    with pytest.raises(RepoNotIndexedError):
        container.orchestrator.answer(
            question="Where is billing?", repo_id="nobody/nothing", request_id="t-7"
        )


def test_no_matching_code_returns_a_refusal_not_a_guess(indexed_container: Container):
    answer = indexed_container.orchestrator.answer(
        question="zxqv flibbertigibbet wombat", repo_id=REPO, request_id="t-8"
    )
    assert "no_context" in answer.warnings or answer.sources
    if not answer.sources:
        assert "could not find" in answer.answer.lower()


def test_unindexed_repo_is_counted_as_not_indexed_not_failed(container: Container):
    from codebase_rag.metrics import CHAT_REQUESTS

    before = CHAT_REQUESTS.value(intent="code_question", outcome="not_indexed")
    with pytest.raises(RepoNotIndexedError):
        container.orchestrator.answer(question="Where is billing?", repo_id="nobody/none", request_id="t-9")
    assert CHAT_REQUESTS.value(intent="code_question", outcome="not_indexed") == before + 1
