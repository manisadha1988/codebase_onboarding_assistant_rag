"""Composition root: the only place that knows which concrete implementations are wired together.

Everything else depends on protocols and receives its collaborators through constructors,
which keeps modules testable and makes swapping a provider a one-line change here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import SecretStr

from codebase_rag.agents import (
    CodeQAAgent,
    FaqAgent,
    GroundingVerifier,
    Intent,
    IntentRouter,
    Orchestrator,
)
from codebase_rag.agents.base import Agent
from codebase_rag.config import Settings
from codebase_rag.embeddings import Embedder, HashingEmbedder, OpenAICompatibleEmbedder
from codebase_rag.errors import ConfigError
from codebase_rag.http_client import JsonHttpClient
from codebase_rag.ingestion import IngestionService, IngestJobService
from codebase_rag.llm import AnthropicClient, LLMClient, OpenAIChatClient
from codebase_rag.prompts import SYSTEM_CODE_QA, SYSTEM_OVERVIEW
from codebase_rag.retrieval.provider import RetrieverProvider, priority_boost
from codebase_rag.sources import FileFilter, GitHubRepoSpec, GitHubSource, LocalSource, RepoSource
from codebase_rag.storage import ChunkStore, Database, FaqStore, RunStore


@dataclass
class Container:
    settings: Settings
    db: Database
    chunk_store: ChunkStore
    faq_store: FaqStore
    run_store: RunStore
    embedder: Embedder
    llm: LLMClient | None
    retrievers: RetrieverProvider
    orchestrator: Orchestrator
    ingestion: IngestionService
    jobs: IngestJobService
    github_source_factory: Callable[[GitHubRepoSpec], RepoSource]

    def build_github_source(self, spec: GitHubRepoSpec) -> RepoSource:
        return self.github_source_factory(spec)

    def build_local_source(self, path: str) -> RepoSource:
        return LocalSource(
            path,
            prune_dirs=self.settings.ingestion.exclude_dirs,
            max_hash_bytes=self.settings.ingestion.max_file_bytes,
        )

    def close(self) -> None:
        self.jobs.shutdown(wait=False)


def build_container(settings: Settings) -> Container:
    db = Database(settings.storage.sqlite_path)
    chunk_store = ChunkStore(db)
    faq_store = FaqStore(db)
    run_store = RunStore(db)
    faq_store.seed_from_file(settings.faq.seed_file)

    embedder = _build_embedder(settings)
    llm = _build_llm(settings)

    file_filter = FileFilter.from_settings(settings.ingestion)
    ingestion = IngestionService(
        store=chunk_store,
        embedder=embedder,
        file_filter=file_filter,
        chunk_max_chars=settings.ingestion.chunk_max_chars,
        chunk_overlap_lines=settings.ingestion.chunk_overlap_lines,
        files_per_commit=settings.ingestion.files_per_commit,
    )

    retrievers = RetrieverProvider(
        chunk_store,
        embedder,
        candidate_k=settings.retrieval.candidate_k,
        rrf_k=settings.retrieval.rrf_k,
    )
    router = IntentRouter(faq_store, match_threshold=settings.faq.match_threshold)
    agents: dict[Intent, Agent] = {
        Intent.CODE_QUESTION: CodeQAAgent(
            name="code_qa",
            retrievers=retrievers,
            llm=llm,
            system_prompt=SYSTEM_CODE_QA,
            top_k=settings.retrieval.top_k,
            max_context_chars=settings.retrieval.max_context_chars,
        ),
        Intent.OVERVIEW: CodeQAAgent(
            name="overview",
            retrievers=retrievers,
            llm=llm,
            system_prompt=SYSTEM_OVERVIEW,
            top_k=settings.retrieval.top_k,
            max_context_chars=settings.retrieval.max_context_chars,
            query_suffix="architecture entry point readme configuration",
            path_boost=priority_boost(settings.ingestion.priority_files),
            include_tree=True,
        ),
        Intent.FAQ: FaqAgent(),
    }
    orchestrator = Orchestrator(router=router, agents=agents, verifier=GroundingVerifier())

    github_http = JsonHttpClient(
        timeout_seconds=settings.github.timeout_seconds,
        max_retries=settings.github.max_retries,
    )

    def github_source(spec: GitHubRepoSpec) -> RepoSource:
        return GitHubSource(
            spec.owner,
            spec.name,
            http=github_http,
            api_base_url=settings.github.api_base_url,
            token=_secret_value(settings.secrets.github_token),
            ref=spec.ref,
        )

    jobs = IngestJobService(
        runs=run_store,
        pipeline=ingestion,
        source_factory=github_source,
        max_workers=settings.ingestion.max_concurrent_jobs,
    )

    return Container(
        settings=settings,
        db=db,
        chunk_store=chunk_store,
        faq_store=faq_store,
        run_store=run_store,
        embedder=embedder,
        llm=llm,
        retrievers=retrievers,
        orchestrator=orchestrator,
        ingestion=ingestion,
        jobs=jobs,
        github_source_factory=github_source,
    )


def _build_embedder(settings: Settings) -> Embedder:
    cfg = settings.embeddings
    if cfg.provider == "hashing":
        return HashingEmbedder(dimensions=cfg.dimensions)
    api_key = _secret_value(settings.secrets.openai_api_key)
    if not api_key:
        raise ConfigError("embeddings.provider = 'openai' requires OPENAI_API_KEY")
    return OpenAICompatibleEmbedder(
        http=JsonHttpClient(timeout_seconds=cfg.timeout_seconds, max_retries=2),
        api_key=api_key,
        base_url=cfg.base_url,
        model=cfg.model,
        dimensions=cfg.dimensions,
        batch_size=cfg.batch_size,
    )


def _build_llm(settings: Settings) -> LLMClient | None:
    cfg = settings.llm
    if cfg.provider == "extractive":
        return None
    http = JsonHttpClient(
        timeout_seconds=cfg.timeout_seconds,
        max_retries=cfg.max_retries,
        backoff_seconds=1.0,
    )
    if cfg.provider == "openai":
        api_key = _secret_value(settings.secrets.openai_api_key)
        if not api_key:
            raise ConfigError("llm.provider = 'openai' requires OPENAI_API_KEY")
        return OpenAIChatClient(
            http=http,
            api_key=api_key,
            model=cfg.model,
            base_url=cfg.base_url,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
        )
    api_key = _secret_value(settings.secrets.anthropic_api_key)
    if not api_key:
        raise ConfigError("llm.provider = 'anthropic' requires ANTHROPIC_API_KEY")
    return AnthropicClient(
        http=http,
        api_key=api_key,
        model=cfg.model,
        base_url=cfg.base_url,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
    )


def _secret_value(secret: SecretStr | None) -> str | None:
    return secret.get_secret_value() if secret is not None else None
