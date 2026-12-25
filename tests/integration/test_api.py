import pytest

from codebase_rag.api.app import build_app
from codebase_rag.config import Settings
from codebase_rag.container import Container, build_container
from tests.support import ASGIClient, make_settings

pytestmark = pytest.mark.integration

REPO = "local/sample_repo"


def test_index_page_is_served(api: ASGIClient):
    response = api.get("/")
    assert response.status == 200
    assert b"Codebase Onboarding Assistant" in response.body


def test_static_assets_are_served(api: ASGIClient):
    response = api.get("/static/app.js")
    assert response.status == 200
    assert b"textContent" in response.body


def test_health_reports_providers(api: ASGIClient):
    body = api.get("/health").json()
    assert body["status"] == "ok"
    assert body["llm"] == "extractive"
    assert body["embeddings"].startswith("hashing:")


def test_request_id_is_echoed_and_generated(api: ASGIClient):
    generated = api.get("/health").headers["x-request-id"]
    assert len(generated) == 32
    echoed = api.get("/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"]
    assert echoed == "abc-123"


def test_unsafe_request_id_is_replaced(api: ASGIClient):
    response = api.get("/health", headers={"X-Request-ID": "bad id with spaces & <script>"})
    assert response.headers["x-request-id"] != "bad id with spaces & <script>"


def test_faqs_endpoint_returns_seeded_questions(api: ASGIClient, indexed_container):
    faqs = api.get("/api/faqs").json()["faqs"]
    assert len(faqs) >= 5
    assert all({"id", "question", "category"} <= faq.keys() for faq in faqs)
    assert all("answer" not in faq for faq in faqs)  # answers only flow through /api/chat


def test_repos_endpoint_lists_indexed_repositories(api: ASGIClient, indexed_container):
    body = api.get("/api/repos").json()
    assert body["default_repo"] == "local/sample_repo"
    repo_ids = [r["repo_id"] for r in body["repos"]]
    assert REPO in repo_ids


def test_chat_returns_answer_sources_and_trace(api: ASGIClient, indexed_container):
    response = api.post(
        "/api/chat",
        json_body={"question": "Where are settings read from?", "repo_id": REPO},
    )
    assert response.status == 200
    body = response.json()
    assert body["intent"] == "code_question"
    expected_keys = {"id", "path", "start_line", "end_line", "snippet"}
    assert body["sources"] and expected_keys <= body["sources"][0].keys()
    assert body["trace"][0]["step"] == "route"
    assert "context" not in body  # internal evidence is never exposed to clients


def test_chat_accepts_faq_id_from_the_ui(api: ASGIClient, indexed_container):
    faqs = api.get("/api/faqs").json()["faqs"]
    chosen = next(f for f in faqs if "test suite" in f["question"].lower())
    body = api.post(
        "/api/chat", json_body={"question": chosen["question"], "repo_id": REPO, "faq_id": chosen["id"]}
    ).json()
    assert body["intent"] == "faq"
    assert "pytest" in body["answer"]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "hi", "repo_id": REPO},  # too short
        {"question": "   ", "repo_id": REPO},  # whitespace only
        {"question": "valid question", "repo_id": "no-slash"},  # bad repo id
        {"question": "valid question", "repo_id": REPO, "extra": 1},  # unknown field
        {"repo_id": REPO},  # missing question
    ],
)
def test_chat_validation_errors_return_422(api: ASGIClient, payload):
    response = api.post("/api/chat", json_body=payload)
    assert response.status == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_chat_rejects_malformed_json(api: ASGIClient):
    response = api.post("/api/chat", raw_body=b"{not json")
    assert response.status == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_chat_for_unindexed_repo_is_404(api: ASGIClient):
    response = api.post("/api/chat", json_body={"question": "Where is billing?", "repo_id": "a/b"})
    assert response.status == 404
    assert response.json()["error"]["code"] == "repo_not_indexed"


def test_unknown_faq_id_is_404(api: ASGIClient, indexed_container):
    response = api.post(
        "/api/chat", json_body={"question": "anything here", "repo_id": REPO, "faq_id": "nope"}
    )
    assert response.status == 404


def test_ingest_requires_api_key_when_configured(tmp_path):
    settings = make_settings(tmp_path)
    settings = Settings.model_validate(
        {**settings.model_dump(exclude={"secrets"}), "secrets": {"api_key": "s3cret-key"}}
    )
    container = build_container(settings)
    try:
        client = ASGIClient(build_app(container))
        missing = client.post("/api/ingest", json_body={"repo": "octo/demo"})
        wrong = client.post("/api/ingest", json_body={"repo": "octo/demo"}, headers={"X-API-Key": "nope"})
        assert missing.status == 401
        assert wrong.status == 401
    finally:
        container.close()


def test_ingest_rejects_invalid_repo_reference(tmp_path):
    settings = Settings.model_validate(
        {**make_settings(tmp_path).model_dump(exclude={"secrets"}), "secrets": {"api_key": "k"}}
    )
    container = build_container(settings)
    try:
        client = ASGIClient(build_app(container))
        response = client.post("/api/ingest", json_body={"repo": "not a repo!"}, headers={"X-API-Key": "k"})
        assert response.status == 400
        assert response.json()["error"]["code"] == "invalid_request"
    finally:
        container.close()


def test_unknown_ingest_run_is_404(api: ASGIClient):
    assert api.get("/api/ingest/doesnotexist").status == 404


def test_metrics_endpoint_exposes_chat_counters(api: ASGIClient, indexed_container):
    api.post("/api/chat", json_body={"question": "Where are settings read from?", "repo_id": REPO})
    text = api.get("/metrics").body.decode()
    assert "# TYPE rag_chat_requests_total counter" in text
    assert 'rag_chat_requests_total{intent="code_question",outcome="ok"}' in text
    assert "rag_http_request_seconds_bucket" in text


def test_web_ui_is_not_cached_as_api(api: ASGIClient):
    assert api.get("/nope-not-a-route").status == 404


def test_container_type_is_used_by_app(indexed_container: Container):
    app = build_app(indexed_container)
    assert app.state.container is indexed_container


def test_ingest_is_closed_without_key_when_not_bound_to_loopback(tmp_path):
    settings = Settings.model_validate(
        {**make_settings(tmp_path).model_dump(exclude={"secrets"}), "server": {"host": "0.0.0.0"}}
    )
    container = build_container(settings)
    try:
        response = ASGIClient(build_app(container)).post("/api/ingest", json_body={"repo": "octo/demo"})
        assert response.status == 401
    finally:
        container.close()
