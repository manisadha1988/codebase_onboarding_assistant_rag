"""Ingestion run records, so job status survives restarts and is visible through the API."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from codebase_rag.storage.database import Database

TERMINAL_STATUSES = frozenset({"succeeded", "failed"})


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    repo_id: str
    status: str
    created_at: str
    finished_at: str | None
    stats: dict[str, Any] | None
    error: str | None


class RunStore:
    def __init__(self, db: Database) -> None:
        self._db = db

    def create(self, run_id: str, repo_id: str, status: str = "queued") -> None:
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO ingest_runs (run_id, repo_id, status, created_at) VALUES (?, ?, ?, ?)",
                (run_id, repo_id, status, _now()),
            )

    def update(
        self,
        run_id: str,
        *,
        status: str,
        stats: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        finished = _now() if status in TERMINAL_STATUSES else None
        with self._db.connect() as conn:
            conn.execute(
                "UPDATE ingest_runs SET status = ?, finished_at = COALESCE(?, finished_at), "
                "stats_json = COALESCE(?, stats_json), error = COALESCE(?, error) WHERE run_id = ?",
                (status, finished, json.dumps(stats) if stats is not None else None, error, run_id),
            )

    def get(self, run_id: str) -> RunRecord | None:
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT run_id, repo_id, status, created_at, finished_at, stats_json, error "
                "FROM ingest_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return RunRecord(
            run_id=row["run_id"],
            repo_id=row["repo_id"],
            status=row["status"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
            stats=json.loads(row["stats_json"]) if row["stats_json"] else None,
            error=row["error"],
        )


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")
