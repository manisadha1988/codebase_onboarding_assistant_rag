import numpy as np
import pytest

from codebase_rag.embeddings import HashingEmbedder, l2_normalize
from codebase_rag.retrieval import BM25Index, HybridRetriever, RepoIndex, tokenize
from codebase_rag.retrieval.index import IndexedChunk
from codebase_rag.retrieval.provider import priority_boost


@pytest.mark.parametrize(
    ("text", "expected_subset"),
    [
        ("getUserName", {"get", "user", "name"}),
        ("user_name", {"user", "name"}),
        ("invoices", {"invoice"}),
        ("categories", {"category"}),
    ],
)
def test_tokenizer_splits_identifiers_and_stems_plurals(text, expected_subset):
    assert expected_subset <= set(tokenize(text))


def test_tokenizer_drops_stopwords():
    tokens = tokenize("how do I find the invoice in the database?")
    assert "invoice" in tokens and "database" in tokens
    assert "how" not in tokens and "the" not in tokens


def test_bm25_ranks_documents_containing_query_terms_first():
    docs = [
        tokenize("invoice repository sqlite storage"),
        tokenize("http routes handler"),
        tokenize("unrelated text"),
    ]
    index = BM25Index(docs)
    scores = index.scores(tokenize("sqlite invoice"))
    assert scores.argmax() == 0
    assert scores[1] == 0 and scores[2] == 0


def test_bm25_handles_empty_index():
    index = BM25Index([])
    assert index.scores(["anything"]).size == 0


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(dimensions=128)
    a = embedder.embed_documents(["prorate the monthly price"])[0]
    b = HashingEmbedder(dimensions=128).embed_documents(["prorate the monthly price"])[0]
    assert np.allclose(a, b)
    assert pytest.approx(float(np.linalg.norm(a)), rel=1e-5) == 1.0
    assert embedder.fingerprint.startswith("hashing:") and "128" in embedder.fingerprint


def test_hashing_embedder_empty_input_returns_empty_matrix():
    out = HashingEmbedder(dimensions=64).embed_documents([])
    assert out.shape == (0, 64)


def test_l2_normalize_leaves_zero_rows_alone():
    matrix = l2_normalize(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert np.allclose(matrix[0], [0.0, 0.0])
    assert np.allclose(matrix[1], [0.6, 0.8])


def _index_from(texts: dict[str, str], embedder: HashingEmbedder) -> RepoIndex:
    chunks = tuple(
        IndexedChunk(chunk_id=path, path=path, start_line=1, end_line=5, text=text)
        for path, text in texts.items()
    )
    vectors = embedder.embed_documents([f"{c.path}\n{c.text}" for c in chunks])
    bm25 = BM25Index([tokenize(f"{c.path}\n{c.text}") for c in chunks])
    return RepoIndex(
        repo_id="t/t",
        version=1,
        chunks=chunks,
        vectors=vectors,
        bm25=bm25,
        paths=tuple(sorted(texts)),
    )


def test_hybrid_search_surfaces_the_relevant_file_first():
    embedder = HashingEmbedder(dimensions=256)
    index = _index_from(
        {
            "billing/proration.py": "def prorate(monthly_cents, used_days, total_days): return round(...)",
            "web/routes.py": "def index(request): return render_template('home.html')",
            "docs/notes.md": "Remember to water the plants on Tuesday.",
        },
        embedder,
    )
    retriever = HybridRetriever(index, embedder, candidate_k=10, rrf_k=60)
    hits = retriever.search("how is prorate calculated", top_k=3)
    assert hits[0].path == "billing/proration.py"
    assert hits[0].lexical_rank == 1


def test_hybrid_search_on_empty_index_returns_nothing():
    embedder = HashingEmbedder(dimensions=64)
    retriever = HybridRetriever(RepoIndex.empty("t/t"), embedder)
    assert retriever.search("anything") == []


def test_path_boost_reorders_results():
    embedder = HashingEmbedder(dimensions=256)
    index = _index_from(
        {"src/a.py": "cache eviction policy", "README.md": "cache eviction policy overview"},
        embedder,
    )
    retriever = HybridRetriever(index, embedder)
    boosted = retriever.search("cache eviction", top_k=2, boost=priority_boost(["README.md"], file_boost=10))
    assert boosted[0].path == "README.md"


def test_priority_boost_favours_readme_and_top_level_files():
    boost = priority_boost(["pyproject.toml"], file_boost=2.0, top_level_boost=1.5)
    assert boost("docs/README.md") == 2.0  # priority by name
    assert boost("pyproject.toml") == 3.0  # priority name AND top-level: boosts multiply
    assert boost("app/deep/x.py") == 1.0
    assert boost("Makefile") == 1.5  # top-level only
