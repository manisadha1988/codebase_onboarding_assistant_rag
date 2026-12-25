"""SQLite connection management and schema migrations.

SQLite keeps the service zero-dependency for local use. Store classes depend only on
``Database.connect()``, so moving to Postgres (+ pgvector) means replacing this module
and the SQL in the stores, not the pipeline or agents.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE repos (
        repo_id      TEXT PRIMARY KEY,
        fingerprint  TEXT NOT NULL,
        version      INTEGER NOT NULL DEFAULT 0,
        updated_at   TEXT NOT NULL
    );
    CREATE TABLE files (
        repo_id      TEXT NOT NULL,
        path         TEXT NOT NULL,
        sha          TEXT NOT NULL,
        size         INTEGER NOT NULL,
        chunk_count  INTEGER NOT NULL,
        PRIMARY KEY (repo_id, path)
    );
    CREATE TABLE chunks (
        chunk_id     TEXT PRIMARY KEY,
        repo_id      TEXT NOT NULL,
        path         TEXT NOT NULL,
        start_line   INTEGER NOT NULL,
        end_line     INTEGER NOT NULL,
        text         TEXT NOT NULL,
        embedding    BLOB NOT NULL
    );
    CREATE INDEX idx_chunks_repo_path ON chunks (repo_id, path);
    CREATE TABLE faqs (
        faq_id       TEXT PRIMARY KEY,
        question     TEXT NOT NULL,
        answer       TEXT NOT NULL,
        category     TEXT NOT NULL DEFAULT 'general',
        position     INTEGER NOT NULL DEFAULT 0,
        active       INTEGER NOT NULL DEFAULT 1
    );
    CREATE TABLE ingest_runs (
        run_id       TEXT PRIMARY KEY,
        repo_id      TEXT NOT NULL,
        status       TEXT NOT NULL,
        created_at   TEXT NOT NULL,
        finished_at  TEXT,
        stats_json   TEXT,
        error        TEXT
    );
    CREATE INDEX idx_runs_repo ON ingest_runs (repo_id, created_at);
    """,
)


class Database:
    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    @property
    def path(self) -> Path:
        return self._path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection inside a transaction: commit on success, roll back on error."""
        conn = sqlite3.connect(str(self._path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _migrate(self) -> None:
        with self.connect() as conn:
            current = int(conn.execute("PRAGMA user_version").fetchone()[0])
        for version, script in enumerate(MIGRATIONS[current:], start=current + 1):
            with self.connect() as conn:
                conn.executescript(script)
                conn.execute(f"PRAGMA user_version = {int(version)}")
