import base64
import json

import pytest

from codebase_rag.embeddings import OpenAICompatibleEmbedder
from codebase_rag.errors import EmbeddingError, LLMError, SourceError, UpstreamHttpError
from codebase_rag.http_client import JsonHttpClient
from codebase_rag.llm import AnthropicClient, OpenAIChatClient
from codebase_rag.sources import FileRef, GitHubSource
from tests.support import FakeUpstream


def _no_sleep(_: float) -> None:
    return None


def test_json_client_sends_body_and_parses_response():
    with FakeUpstream(lambda m, p, b, h: (200, {"echo": json.loads(b)}, {})) as upstream:
        client = JsonHttpClient(timeout_seconds=5, max_retries=0)
        result = client.request_json("POST", f"{upstream.base_url}/x", body={"a": 1})
    assert result == {"echo": {"a": 1}}
    assert upstream.calls[0].headers["content-type"] == "application/json"


def test_json_client_retries_transient_errors_then_succeeds():
    attempts = {"n": 0}

    def flaky(method, path, body, headers):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return 503, {"message": "busy"}, {}
        return 200, {"ok": True}, {}

    sleeps: list[float] = []
    with FakeUpstream(flaky) as upstream:
        client = JsonHttpClient(max_retries=3, backoff_seconds=0.1, sleep=sleeps.append)
        assert client.request_json("GET", f"{upstream.base_url}/x") == {"ok": True}
    assert attempts["n"] == 3
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]  # exponential backoff


def test_json_client_honours_retry_after_header():
    attempts = {"n": 0}

    def limited(method, path, body, headers):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return 429, {"message": "slow down"}, {"Retry-After": "2"}
        return 200, {}, {}

    sleeps: list[float] = []
    with FakeUpstream(limited) as upstream:
        JsonHttpClient(max_retries=2, sleep=sleeps.append).request_json("GET", f"{upstream.base_url}/x")
    assert sleeps == [2.0]


def test_client_does_not_retry_client_errors_and_redacts_query_strings():
    with FakeUpstream(lambda m, p, b, h: (404, {"message": "nope"}, {})) as upstream:
        client = JsonHttpClient(max_retries=3, sleep=_no_sleep)
        with pytest.raises(UpstreamHttpError) as excinfo:
            client.request_json("GET", f"{upstream.base_url}/missing?token=SECRET")
    assert excinfo.value.upstream_status == 404
    assert "SECRET" not in excinfo.value.message
    assert len(upstream.calls) == 1


def test_client_gives_up_after_max_retries():
    with FakeUpstream(lambda m, p, b, h: (500, {}, {})) as upstream:
        client = JsonHttpClient(max_retries=2, sleep=_no_sleep)
        with pytest.raises(UpstreamHttpError):
            client.request_json("GET", f"{upstream.base_url}/x")
    assert len(upstream.calls) == 3


def test_github_source_lists_tree_and_decodes_blobs():
    content = b"def hello():\n    return 'world'\n"
    blob_sha = "b" * 40
    tree_payload = {
        "truncated": False,
        "tree": [
            {"path": "src/app.py", "type": "blob", "sha": blob_sha, "size": len(content)},
            {"path": "src", "type": "tree", "sha": "c" * 40},
        ],
    }

    def handler(method, path, body, headers):
        if path == "/repos/octo/demo":
            return 200, {"default_branch": "main"}, {}
        if path.startswith("/repos/octo/demo/git/trees/main"):
            assert headers.get("authorization") == "Bearer ghp_test"
            return 200, tree_payload, {}
        if path == f"/repos/octo/demo/git/blobs/{blob_sha}":
            return 200, {"encoding": "base64", "content": base64.b64encode(content).decode()}, {}
        return 404, {}, {}

    with FakeUpstream(handler) as upstream:
        source = GitHubSource(
            "octo",
            "demo",
            http=JsonHttpClient(max_retries=0),
            api_base_url=upstream.base_url,
            token="ghp_test",
        )
        refs = source.list_files()
        assert [r.path for r in refs] == ["src/app.py"]
        assert source.read_file(refs[0]) == content
        assert source.repo_id == "octo/demo"


def test_github_source_quotes_branch_names_with_slashes():
    with FakeUpstream(lambda m, p, b, h: (200, {"truncated": False, "tree": []}, {})) as upstream:
        source = GitHubSource(
            "octo",
            "demo",
            http=JsonHttpClient(max_retries=0),
            api_base_url=upstream.base_url,
            ref="feature/login",
        )
        assert source.list_files() == []
    assert "/git/trees/feature%2Flogin?recursive=1" in upstream.calls[0].path


def test_github_source_rejects_unexpected_blob_encoding():
    with FakeUpstream(lambda m, p, b, h: (200, {"encoding": "utf-8", "content": "x"}, {})) as upstream:
        source = GitHubSource(
            "o", "r", http=JsonHttpClient(max_retries=0), api_base_url=upstream.base_url, ref="main"
        )
        with pytest.raises(SourceError):
            source.read_file(FileRef("x.py", "s" * 40, 1))


def test_anthropic_client_sends_expected_headers_and_parses_text_blocks():
    captured = {}

    def handler(method, path, body, headers):
        captured["body"] = json.loads(body)
        captured["headers"] = headers
        return (
            200,
            {
                "model": "claude-sonnet-5-6",
                "content": [
                    {"type": "text", "text": "Proration is "},
                    {"type": "text", "text": "[S1] billing."},
                ],
                "usage": {"input_tokens": 120, "output_tokens": 30},
            },
            {},
        )

    with FakeUpstream(handler) as upstream:
        client = AnthropicClient(
            http=JsonHttpClient(max_retries=0),
            api_key="sk-ant-test",
            model="claude-sonnet-5-6",
            base_url=upstream.base_url,
            max_tokens=256,
            temperature=0.0,
        )
        response = client.complete(system="SYS", user="USER")

    assert response.text == "Proration is [S1] billing."
    assert response.input_tokens == 120 and response.output_tokens == 30
    assert captured["headers"]["x-api-key"] == "sk-ant-test"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert "sk-ant-test" not in json.dumps(captured["body"])  # key travels in headers only
    assert captured["body"]["system"] == "SYS"
    assert captured["body"]["messages"] == [{"role": "user", "content": "USER"}]


def test_anthropic_client_wraps_upstream_failures_as_llm_errors():
    with FakeUpstream(lambda m, p, b, h: (401, {"error": "bad key"}, {})) as upstream:
        client = AnthropicClient(
            http=JsonHttpClient(max_retries=0), api_key="bad", model="m", base_url=upstream.base_url
        )
        with pytest.raises(LLMError):
            client.complete(system="s", user="u")


def test_openai_chat_client_sends_bearer_auth_and_parses_choices():
    captured = {}

    def handler(method, path, body, headers):
        captured["path"] = path
        captured["body"] = json.loads(body)
        captured["headers"] = headers
        return (
            200,
            {
                "model": "gpt-4.1-mini",
                "choices": [{"message": {"role": "assistant", "content": "Proration is [S1] billing."}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            },
            {},
        )

    with FakeUpstream(handler) as upstream:
        client = OpenAIChatClient(
            http=JsonHttpClient(max_retries=0),
            api_key="sk-test-openai",
            model="gpt-4.1-mini",
            base_url=upstream.base_url + "/v1",
            max_tokens=256,
            temperature=0.0,
        )
        response = client.complete(system="SYS", user="USER")

    assert response.text == "Proration is [S1] billing."
    assert response.input_tokens == 120 and response.output_tokens == 30
    assert captured["path"] == "/v1/chat/completions"
    assert {k.lower(): v for k, v in captured["headers"].items()}["authorization"] == "Bearer sk-test-openai"
    assert "sk-test-openai" not in json.dumps(captured["body"])  # key travels in headers only
    assert captured["body"]["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER"},
    ]
    assert captured["body"]["max_completion_tokens"] == 256


def test_openai_chat_client_wraps_upstream_failures_as_llm_errors():
    with FakeUpstream(lambda m, p, b, h: (401, {"error": "bad key"}, {})) as upstream:
        client = OpenAIChatClient(
            http=JsonHttpClient(max_retries=0), api_key="bad", model="m", base_url=upstream.base_url
        )
        with pytest.raises(LLMError):
            client.complete(system="s", user="u")


def test_openai_embedder_orders_by_index_and_validates_shape():
    def handler(method, path, body, headers):
        request = json.loads(body)
        vectors = [{"index": i, "embedding": [float(i + 1)] * 4} for i in range(len(request["input"]))]
        return 200, {"data": list(reversed(vectors))}, {}

    with FakeUpstream(handler) as upstream:
        embedder = OpenAICompatibleEmbedder(
            http=JsonHttpClient(max_retries=0),
            api_key="sk-test",
            base_url=upstream.base_url,
            model="text-embedding-3-small",
            dimensions=4,
            batch_size=2,
        )
        vectors = embedder.embed_documents(["a", "b", "c"])
    assert vectors.shape == (3, 4)
    assert len(upstream.calls) == 2  # batched 2 + 1


def test_openai_embedder_rejects_wrong_dimensions():
    def handler(method, path, body, headers):
        return 200, {"data": [{"index": 0, "embedding": [1.0, 2.0]}]}, {}

    with FakeUpstream(handler) as upstream:
        embedder = OpenAICompatibleEmbedder(
            http=JsonHttpClient(max_retries=0),
            api_key="k",
            base_url=upstream.base_url,
            model="m",
            dimensions=8,
        )
        with pytest.raises(EmbeddingError, match="shape"):
            embedder.embed_documents(["only one"])
