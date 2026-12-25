import time
from pathlib import Path

import pytest

from codebase_rag.container import Container
from codebase_rag.errors import ConflictError, NotFoundError
from codebase_rag.evals import EvalRunner, load_dataset, write_report
from codebase_rag.ingestion import IngestJobService
from codebase_rag.sources import GitHubRepoSpec, LocalSource
from tests.support import GOLDEN_FILE, SAMPLE_REPO

pytestmark = pytest.mark.integration


def _wait_for(container: Container, run_id: str, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = container.jobs.get(run_id)
        if run.status in {"succeeded", "failed"}:
            return run
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} did not finish")


def _local_factory(spec: GitHubRepoSpec):
    return LocalSource(SAMPLE_REPO, repo_id=spec.repo_id)


def test_background_job_indexes_and_records_stats(container: Container):
    jobs = IngestJobService(
        runs=container.run_store,
        pipeline=container.ingestion,
        source_factory=_local_factory,
        max_workers=1,
    )
    try:
        run = jobs.submit(GitHubRepoSpec("octo", "demo"))
        finished = None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            finished = jobs.get(run.run_id)
            if finished.status in {"succeeded", "failed"}:
                break
            time.sleep(0.02)
        assert finished is not None and finished.status == "succeeded"
        assert finished.stats is not None and finished.stats["files_indexed"] > 0
        assert finished.finished_at is not None
    finally:
        jobs.shutdown(wait=True)


def test_concurrent_ingest_of_same_repo_is_rejected(container: Container):
    def slow_factory(spec):
        time.sleep(0.5)
        return LocalSource(SAMPLE_REPO, repo_id=spec.repo_id)

    jobs = IngestJobService(
        runs=container.run_store,
        pipeline=container.ingestion,
        source_factory=slow_factory,
        max_workers=2,
    )
    try:
        jobs.submit(GitHubRepoSpec("octo", "slow"))
        with pytest.raises(ConflictError):
            jobs.submit(GitHubRepoSpec("octo", "slow"))
    finally:
        jobs.shutdown(wait=True)


def test_failed_job_is_recorded_not_raised(container: Container):
    def broken_factory(spec):
        raise RuntimeError("upstream exploded")

    jobs = IngestJobService(
        runs=container.run_store,
        pipeline=container.ingestion,
        source_factory=broken_factory,
        max_workers=1,
    )
    try:
        run = jobs.submit(GitHubRepoSpec("octo", "broken"))
        deadline = time.monotonic() + 10
        while jobs.get(run.run_id).status not in {"succeeded", "failed"} and time.monotonic() < deadline:
            time.sleep(0.02)
        final = jobs.get(run.run_id)
        assert final.status == "failed"
        assert "upstream exploded" in (final.error or "")
    finally:
        jobs.shutdown(wait=True)


def test_unknown_run_lookup_raises_not_found(container: Container):
    with pytest.raises(NotFoundError):
        container.jobs.get("nope")


def test_golden_dataset_passes_all_quality_gates(indexed_container: Container, tmp_path: Path):
    dataset = load_dataset(GOLDEN_FILE)
    runner = EvalRunner(indexed_container.orchestrator, indexed_container.settings.evals)
    report = runner.run(dataset, repo_id="local/sample_repo")

    assert report.failures == [], report.failures
    assert report.passed
    assert report.summary["intent_accuracy"] == pytest.approx(1.0)
    assert report.summary["hit_rate"] >= indexed_container.settings.evals.min_hit_rate
    assert report.summary["grounded_rate"] >= indexed_container.settings.evals.min_grounded_rate


def test_eval_report_is_written_as_json(indexed_container: Container, tmp_path: Path):
    dataset = load_dataset(GOLDEN_FILE)
    report = EvalRunner(indexed_container.orchestrator, indexed_container.settings.evals).run(
        dataset, repo_id="local/sample_repo"
    )
    path = write_report(report, tmp_path / "reports")
    assert path.exists()
    assert '"cases"' in path.read_text(encoding="utf-8")


def test_eval_thresholds_fail_when_quality_drops(indexed_container: Container):
    from codebase_rag.config import EvalSettings

    strict = EvalSettings(min_intent_accuracy=1.0, min_hit_rate=1.0, min_mrr=1.0, min_grounded_rate=1.0)
    dataset = load_dataset(GOLDEN_FILE)
    report = EvalRunner(indexed_container.orchestrator, strict).run(dataset, repo_id="local/sample_repo")
    # MRR of 1.0 requires the expected file to always rank first, which is deliberately unlikely.
    assert not report.passed
    assert any("mrr" in failure for failure in report.failures)
