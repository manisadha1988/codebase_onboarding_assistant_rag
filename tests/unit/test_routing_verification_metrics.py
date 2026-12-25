import json
import logging

import pytest

from codebase_rag.agents import AgentResult, GroundingVerifier, Intent, IntentRouter, Source
from codebase_rag.errors import ConfigError, NotFoundError
from codebase_rag.evals.dataset import load_dataset
from codebase_rag.evals.metrics import percentile, recall_at_k, reciprocal_rank, term_coverage
from codebase_rag.logging_setup import JsonFormatter, log_event
from codebase_rag.metrics import MetricsRegistry
from codebase_rag.storage import Database, FaqStore, faq_id_for
from tests.support import FAQ_FILE


@pytest.fixture
def faq_store(tmp_path) -> FaqStore:
    store = FaqStore(Database(tmp_path / "faq.db"))
    store.seed_from_file(FAQ_FILE)
    return store


# --- routing --------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("Give me an overview of this repo", Intent.OVERVIEW),
        ("What is the architecture here?", Intent.OVERVIEW),
        ("Where should I start reading?", Intent.FAQ),  # matches a seeded FAQ, which wins
        ("What is the tech stack?", Intent.OVERVIEW),
        ("How does retry logic work in the HTTP client?", Intent.CODE_QUESTION),
        ("Which function writes invoices?", Intent.CODE_QUESTION),
    ],
)
def test_router_intent_by_question(faq_store, question, intent):
    router = IntentRouter(faq_store, match_threshold=0.5)
    assert router.classify(question).intent is intent


def test_router_prefers_explicit_faq_id(faq_store):
    router = IntentRouter(faq_store, match_threshold=0.5)
    faq_id = faq_id_for("How do I run the test suite?")
    decision = router.classify("anything at all", faq_id=faq_id)
    assert decision.intent is Intent.FAQ
    assert decision.reason == "explicit_faq"
    assert decision.faq is not None and decision.faq.faq_id == faq_id


def test_router_rejects_unknown_faq_id(faq_store):
    with pytest.raises(NotFoundError):
        IntentRouter(faq_store, match_threshold=0.5).classify("x y z", faq_id="does-not-exist")


def test_faq_match_threshold_is_respected(faq_store):
    assert faq_store.best_match("quantum chromodynamics", threshold=0.5) is None
    match = faq_store.best_match("how do I run the test suite", threshold=0.5)
    assert match is not None and match[0].question == "How do I run the test suite?"


def test_faq_seed_is_idempotent_and_updates_answers(tmp_path):
    store = FaqStore(Database(tmp_path / "faq.db"))
    seed = tmp_path / "faqs.json"
    seed.write_text(json.dumps([{"question": "Q one?", "answer": "A1"}]), encoding="utf-8")
    store.seed_from_file(seed)
    seed.write_text(json.dumps([{"question": "Q one?", "answer": "A2"}]), encoding="utf-8")
    assert store.seed_from_file(seed) == 1
    faqs = store.list_active()
    assert len(faqs) == 1 and faqs[0].answer == "A2"


def test_faq_seed_validation_errors(tmp_path):
    store = FaqStore(Database(tmp_path / "faq.db"))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"question": "", "answer": "x"}]), encoding="utf-8")
    with pytest.raises(ConfigError):
        store.seed_from_file(bad)


def test_missing_faq_seed_file_is_not_fatal(tmp_path):
    assert FaqStore(Database(tmp_path / "f.db")).seed_from_file(tmp_path / "none.json") == 0


# --- verification ---------------------------------------------------------


def _result(answer: str, sources: list[Source] | None = None) -> AgentResult:
    return AgentResult(agent="code_qa", answer=answer, sources=sources or [])


SOURCES = [
    Source("S1", "app/services/billing.py", 1, 20, 0.9, "def prorate"),
    Source("S2", "app/config.py", 1, 10, 0.5, "BILLING"),
]


def test_verifier_passes_well_cited_answers():
    verdict = GroundingVerifier().verify(_result("Proration is in `app/services/billing.py` [S1].", SOURCES))
    assert verdict.grounded and verdict.warnings == ()


def test_verifier_flags_citations_that_were_never_provided():
    verdict = GroundingVerifier().verify(_result("See [S1] and [S9].", SOURCES))
    assert not verdict.grounded
    assert "unknown_citations:S9" in verdict.warnings


def test_verifier_flags_invented_file_paths():
    verdict = GroundingVerifier().verify(_result("Look in `app/payments/stripe.py` [S1].", SOURCES))
    assert not verdict.grounded
    assert any(w.startswith("unsupported_paths:") for w in verdict.warnings)


def test_verifier_accepts_paths_given_as_suffixes():
    verdict = GroundingVerifier().verify(_result("Check billing.py [S1].", SOURCES))
    assert verdict.grounded


def test_verifier_warns_on_uncited_answers_but_does_not_fail_them():
    verdict = GroundingVerifier().verify(_result("Proration divides by days.", SOURCES))
    assert "uncited_answer" in verdict.warnings


def test_verifier_treats_source_free_answers_as_grounded():
    assert GroundingVerifier().verify(_result("I could not find that.")).grounded


# --- metrics --------------------------------------------------------------


def test_recall_and_reciprocal_rank():
    retrieved = ["a.py", "b.py", "c.py"]
    assert recall_at_k(["b.py", "z.py"], retrieved) == 0.5
    assert reciprocal_rank(["c.py"], retrieved) == pytest.approx(1 / 3)
    assert reciprocal_rank(["z.py"], retrieved) == 0.0


def test_term_coverage_is_case_insensitive():
    assert term_coverage(["Prorate", "cents"], "the PRORATE function rounds to cents") == 1.0
    assert term_coverage(["missing"], "nothing here") == 0.0


def test_percentiles_use_nearest_rank():
    values = [1, 2, 3, 4, 100]
    assert percentile(values, 50) == 3
    assert percentile(values, 95) == 100
    assert percentile([], 95) == 0.0


def test_dataset_loader_rejects_duplicate_case_ids(tmp_path):
    payload = {
        "name": "dup",
        "repo": {"path": "x"},
        "cases": [
            {"id": "same", "question": "What is this?", "intent": "code_question"},
            {"id": "same", "question": "What is that?", "intent": "code_question"},
        ],
    }
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate"):
        load_dataset(path)


def test_shipped_golden_dataset_is_valid():
    from tests.support import GOLDEN_FILE

    dataset = load_dataset(GOLDEN_FILE)
    assert len(dataset.cases) >= 8


# --- metrics registry and logging ----------------------------------------


def test_counter_and_histogram_render_prometheus_text():
    registry = MetricsRegistry()
    requests = registry.counter("demo_requests_total", "Requests.", ("route",))
    latency = registry.histogram("demo_seconds", "Latency.", ("route",), buckets=(0.1, 1.0))
    requests.inc(route="/a")
    requests.inc(2, route="/a")
    latency.observe(0.05, route="/a")
    latency.observe(0.5, route="/a")

    text = registry.render()
    assert 'demo_requests_total{route="/a"} 3.0' in text
    assert 'demo_seconds_bucket{route="/a",le="0.1"} 1' in text
    assert 'demo_seconds_bucket{route="/a",le="+Inf"} 2' in text
    assert 'demo_seconds_count{route="/a"} 2' in text
    assert requests.value(route="/a") == 3


def test_metric_label_mismatch_is_an_error():
    registry = MetricsRegistry()
    counter = registry.counter("c_total", "c", ("a",))
    with pytest.raises(ValueError):
        counter.inc(b="x")


def test_metric_name_cannot_change_type():
    registry = MetricsRegistry()
    registry.counter("same_name", "x")
    with pytest.raises(ValueError):
        registry.histogram("same_name", "x")


def test_json_log_formatter_emits_event_and_fields(caplog):
    logger = logging.getLogger("codebase_rag.test")
    record = logger.makeRecord("codebase_rag.test", logging.INFO, __file__, 1, "demo.event", (), None)
    record.fields = {"repo": "a/b", "count": 3}
    line = JsonFormatter().format(record)
    payload = json.loads(line)
    assert payload["event"] == "demo.event"
    assert payload["repo"] == "a/b" and payload["count"] == 3
    assert "request_id" in payload


def test_log_event_helper_attaches_fields(caplog):
    logger = logging.getLogger("codebase_rag.test.helper")
    with caplog.at_level(logging.INFO, logger="codebase_rag.test.helper"):
        log_event(logger, "thing.happened", size=2)
    assert caplog.records[-1].fields == {"size": 2}
