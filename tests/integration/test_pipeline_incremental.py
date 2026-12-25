import shutil
from pathlib import Path

import pytest

from codebase_rag.container import Container
from codebase_rag.sources import LocalSource
from tests.support import SAMPLE_REPO

pytestmark = pytest.mark.integration


@pytest.fixture
def repo_copy(tmp_path: Path) -> Path:
    target = tmp_path / "repo"
    shutil.copytree(SAMPLE_REPO, target)
    return target


def test_first_run_indexes_every_supported_file(container: Container, repo_copy: Path):
    stats = container.ingestion.run(LocalSource(repo_copy, repo_id="local/repo"))
    assert stats.files_indexed > 0
    assert stats.chunks_written > 0
    assert stats.files_unchanged == 0
    assert stats.errors == []


def test_second_run_without_changes_skips_everything(container: Container, repo_copy: Path):
    source = LocalSource(repo_copy, repo_id="local/repo")
    container.ingestion.run(source)
    stats = container.ingestion.run(source)
    assert stats.files_indexed == 0
    assert stats.chunks_written == 0
    assert stats.files_unchanged == stats.files_discovered - sum(stats.skipped.values())


def test_editing_a_file_reindexes_only_that_file(container: Container, repo_copy: Path):
    source = LocalSource(repo_copy, repo_id="local/repo")
    container.ingestion.run(source)
    target = repo_copy / "app" / "config.py"
    target.write_text(target.read_text(encoding="utf-8") + "\nNEW_SETTING = 'added'\n", encoding="utf-8")

    stats = container.ingestion.run(source)
    assert stats.files_indexed == 1
    assert stats.files_unchanged > 0

    index = container.chunk_store.load_index("local/repo")
    assert any("NEW_SETTING" in chunk.text for chunk in index.chunks)


def test_deleted_files_are_pruned_from_the_index(container: Container, repo_copy: Path):
    source = LocalSource(repo_copy, repo_id="local/repo")
    container.ingestion.run(source)
    (repo_copy / "app" / "services" / "users.py").unlink()

    stats = container.ingestion.run(source)
    assert stats.files_removed == 1
    assert "app/services/users.py" not in container.chunk_store.load_index("local/repo").paths


def test_embedder_change_triggers_full_reindex(container: Container, repo_copy: Path):
    from codebase_rag.embeddings import HashingEmbedder
    from codebase_rag.ingestion import IngestionService
    from codebase_rag.sources import FileFilter

    source = LocalSource(repo_copy, repo_id="local/repo")
    container.ingestion.run(source)

    new_service = IngestionService(
        store=container.chunk_store,
        embedder=HashingEmbedder(dimensions=128),  # different fingerprint
        file_filter=FileFilter.from_settings(container.settings.ingestion),
        chunk_max_chars=600,
        chunk_overlap_lines=2,
        files_per_commit=3,
    )
    stats = new_service.run(source)
    assert stats.full_reindex is True
    assert stats.files_indexed == stats.files_discovered - sum(stats.skipped.values())


def test_unreadable_file_is_recorded_without_aborting_the_run(container: Container, repo_copy: Path):
    from codebase_rag.errors import SourceError

    class FlakySource(LocalSource):
        def read_file(self, ref):  # type: ignore[override]
            if ref.path.endswith("routes.py"):
                raise SourceError("simulated read failure")
            return super().read_file(ref)

    stats = container.ingestion.run(FlakySource(repo_copy, repo_id="local/repo"))
    assert any("routes.py" in error for error in stats.errors)
    assert stats.files_indexed > 0  # everything else still indexed
