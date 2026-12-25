from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from codebase_rag.api.app import build_app
from codebase_rag.config import Settings
from codebase_rag.container import Container, build_container
from tests.support import ASGIClient, make_settings

# Never route localhost test traffic through a developer's HTTP proxy.
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def container(settings: Settings) -> Iterator[Container]:
    built = build_container(settings)
    yield built
    built.close()


@pytest.fixture
def api(container: Container) -> ASGIClient:
    return ASGIClient(build_app(container))


@pytest.fixture
def indexed_container(container: Container) -> Container:
    from codebase_rag.sources import LocalSource
    from tests.support import SAMPLE_REPO

    container.ingestion.run(LocalSource(SAMPLE_REPO, repo_id="local/sample_repo"))
    return container
