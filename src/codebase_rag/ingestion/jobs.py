"""Background ingestion jobs for the HTTP API.

A bounded thread pool runs ingestion so requests return immediately with a run id. Only
one job per repository may run at a time; a second submission gets a 409 instead of racing
the first one's writes.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from codebase_rag.errors import ConflictError, NotFoundError
from codebase_rag.ingestion.pipeline import IngestionService
from codebase_rag.logging_setup import log_event
from codebase_rag.metrics import INGEST_RUNS
from codebase_rag.sources.base import RepoSource
from codebase_rag.sources.spec import GitHubRepoSpec
from codebase_rag.storage.run_store import RunRecord, RunStore

_logger = logging.getLogger("codebase_rag.ingestion.jobs")


class IngestJobService:
    def __init__(
        self,
        *,
        runs: RunStore,
        pipeline: IngestionService,
        source_factory: Callable[[GitHubRepoSpec], RepoSource],
        max_workers: int,
    ) -> None:
        self._runs = runs
        self._pipeline = pipeline
        self._factory = source_factory
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ingest")
        self._active: dict[str, str] = {}
        self._lock = threading.Lock()

    def submit(self, spec: GitHubRepoSpec) -> RunRecord:
        with self._lock:
            if spec.repo_id in self._active:
                raise ConflictError(f"an ingestion for {spec.repo_id} is already running")
            run_id = uuid.uuid4().hex
            self._active[spec.repo_id] = run_id
            self._runs.create(run_id, spec.repo_id)
        self._executor.submit(self._execute, run_id, spec)
        record = self._runs.get(run_id)
        assert record is not None  # created one line above
        return record

    def get(self, run_id: str) -> RunRecord:
        record = self._runs.get(run_id)
        if record is None:
            raise NotFoundError(f"unknown ingestion run {run_id}")
        return record

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def _execute(self, run_id: str, spec: GitHubRepoSpec) -> None:
        self._runs.update(run_id, status="running")
        try:
            source = self._factory(spec)
            stats = self._pipeline.run(source)
            self._runs.update(run_id, status="succeeded", stats=stats.to_dict())
            INGEST_RUNS.inc(status="succeeded")
        except Exception as exc:
            message = str(getattr(exc, "message", exc))[:500]
            self._runs.update(run_id, status="failed", error=message)
            INGEST_RUNS.inc(status="failed")
            log_event(
                _logger,
                "ingest.failed",
                level=logging.ERROR,
                run_id=run_id,
                repo=spec.repo_id,
                error=message,
            )
        finally:
            with self._lock:
                self._active.pop(spec.repo_id, None)
