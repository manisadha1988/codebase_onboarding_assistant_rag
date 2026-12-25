"""Golden dataset schema and loader.

A dataset pins down the repository to index, the questions to ask, and what a good answer
must contain: the expected intent, the files that should be retrieved, and key terms.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from codebase_rag.errors import ConfigError


class EvalRepo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(description="Local directory to index for this evaluation")


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=3, max_length=2000)
    intent: Literal["code_question", "overview", "faq"]
    expected_paths: list[str] = Field(default_factory=list)
    expected_terms: list[str] = Field(default_factory=list)


class EvalDataset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    repo: EvalRepo
    cases: list[EvalCase] = Field(min_length=1)


def load_dataset(path: str | Path) -> EvalDataset:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"eval dataset not found: {source}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"eval dataset is not valid JSON: {source}: {exc}") from exc
    try:
        dataset = EvalDataset.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid eval dataset {source}: {exc}") from exc

    ids = [case.id for case in dataset.cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ConfigError(f"duplicate eval case ids: {', '.join(duplicates)}")
    return dataset
