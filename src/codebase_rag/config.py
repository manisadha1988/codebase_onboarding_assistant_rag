"""Typed configuration.

Precedence (lowest -> highest):
  1. Defaults declared on the models below
  2. config/settings.toml (or the file named by RAG_CONFIG / --config)
  3. Environment overrides using RAG_<SECTION>__<KEY>, e.g. RAG_LLM__PROVIDER=openai

Secrets are read only from the environment and never from the TOML file.
Unknown keys are rejected so typos fail fast instead of being silently ignored.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from codebase_rag.errors import ConfigError

DEFAULT_CONFIG_PATH = "config/settings.toml"
ENV_PREFIX = "RAG_"
ENV_SEPARATOR = "__"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AppSettings(_Section):
    name: str = "codebase-onboarding-rag"
    environment: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True
    default_repo: str | None = None
    web_dir: str = "web"


class ServerSettings(_Section):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)


class StorageSettings(_Section):
    sqlite_path: str = "data/rag.db"


class GitHubSettings(_Section):
    api_base_url: str = "https://api.github.com"
    timeout_seconds: float = Field(default=20.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)


class IngestionSettings(_Section):
    max_file_bytes: int = Field(default=300_000, gt=0)
    chunk_max_chars: int = Field(default=1500, ge=200)
    chunk_overlap_lines: int = Field(default=4, ge=0, le=100)
    files_per_commit: int = Field(default=50, ge=1)
    max_concurrent_jobs: int = Field(default=2, ge=1, le=16)
    include_extensions: list[str] = Field(
        default_factory=lambda: [
            ".py",
            ".md",
            ".rst",
            ".txt",
            ".toml",
            ".yaml",
            ".yml",
            ".json",
            ".cfg",
            ".ini",
            ".js",
            ".jsx",
            ".ts",
            ".tsx",
            ".go",
            ".java",
            ".kt",
            ".rs",
            ".rb",
            ".php",
            ".cs",
            ".c",
            ".h",
            ".cpp",
            ".hpp",
            ".swift",
            ".sql",
            ".sh",
            ".html",
            ".css",
            ".scss",
        ]
    )
    include_filenames: list[str] = Field(default_factory=lambda: ["Dockerfile", "Makefile"])
    exclude_dirs: list[str] = Field(
        default_factory=lambda: [
            ".git",
            "node_modules",
            "vendor",
            "dist",
            "build",
            "target",
            "coverage",
            ".venv",
            "venv",
            "__pycache__",
            ".idea",
            ".vscode",
        ]
    )
    exclude_globs: list[str] = Field(default_factory=lambda: ["*.min.js", "*.lock", "*.map"])
    priority_files: list[str] = Field(
        default_factory=lambda: ["README.md", "pyproject.toml", "package.json", "Makefile"]
    )


class EmbeddingSettings(_Section):
    provider: Literal["hashing", "openai"] = "hashing"
    dimensions: int = Field(default=512, ge=32, le=4096)
    model: str = "text-embedding-3-small"
    base_url: str = "https://api.openai.com/v1"
    batch_size: int = Field(default=64, ge=1, le=512)
    timeout_seconds: float = Field(default=30.0, gt=0)


class RetrievalSettings(_Section):
    top_k: int = Field(default=6, ge=1, le=50)
    candidate_k: int = Field(default=24, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1)
    max_context_chars: int = Field(default=12_000, ge=1000)


class LLMSettings(_Section):
    provider: Literal["extractive", "openai", "anthropic"] = "extractive"
    model: str = "gpt-4.1-mini"  # OpenAI default; set a Claude model when provider = "anthropic"
    base_url: str = "https://api.openai.com/v1"
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)


class FaqSettings(_Section):
    seed_file: str = "config/faqs.json"
    match_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class EvalSettings(_Section):
    dataset: str = "evals/golden.json"
    report_dir: str = "reports"
    min_intent_accuracy: float = Field(default=0.9, ge=0.0, le=1.0)
    min_hit_rate: float = Field(default=0.8, ge=0.0, le=1.0)
    min_mrr: float = Field(default=0.6, ge=0.0, le=1.0)
    min_grounded_rate: float = Field(default=0.9, ge=0.0, le=1.0)


class Secrets(BaseModel):
    """Credentials loaded from the environment. Values are SecretStr so they never log."""

    model_config = ConfigDict(frozen=True)

    github_token: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    api_key: SecretStr | None = None  # protects write endpoints (RAG_API_KEY)

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Secrets:
        return cls(
            github_token=_secret(env.get("GITHUB_TOKEN")),
            anthropic_api_key=_secret(env.get("ANTHROPIC_API_KEY")),
            openai_api_key=_secret(env.get("OPENAI_API_KEY")),
            api_key=_secret(env.get("RAG_API_KEY")),
        )


def _secret(value: str | None) -> SecretStr | None:
    return SecretStr(value) if value else None


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    app: AppSettings = Field(default_factory=AppSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    github: GitHubSettings = Field(default_factory=GitHubSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    faq: FaqSettings = Field(default_factory=FaqSettings)
    evals: EvalSettings = Field(default_factory=EvalSettings)
    secrets: Secrets = Field(default_factory=Secrets, exclude=True, repr=False)


def load_settings(
    config_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings from TOML plus environment overrides."""
    environment = dict(os.environ if env is None else env)
    explicit = str(config_path) if config_path else environment.get(f"{ENV_PREFIX}CONFIG")
    path = Path(explicit or DEFAULT_CONFIG_PATH)

    data: dict[str, Any] = {}
    if path.exists():
        try:
            with path.open("rb") as handle:
                data = tomllib.load(handle)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    elif explicit:
        raise ConfigError(f"config file not found: {path}")

    if "secrets" in data:
        raise ConfigError("secrets must be provided as environment variables, not in the config file")

    data = _apply_env_overrides(data, environment)
    try:
        return Settings.model_validate({**data, "secrets": Secrets.from_env(environment)})
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration: {exc}") from exc


def _apply_env_overrides(data: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    for key, raw in env.items():
        if not key.startswith(ENV_PREFIX) or ENV_SEPARATOR not in key:
            continue
        parts = key[len(ENV_PREFIX) :].lower().split(ENV_SEPARATOR)
        node = data
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[parts[-1]] = _coerce_env_value(raw)
    return data


def _coerce_env_value(raw: str) -> Any:
    """Lists and objects are JSON; everything else is left to pydantic's lax coercion."""
    stripped = raw.strip()
    if stripped.startswith(("[", "{")):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"expected JSON for override value: {raw!r}") from exc
    return raw
