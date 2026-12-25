"""Preloaded FAQ table: seeded from a JSON file, served from the database.

Seeding is an idempotent upsert keyed by a hash of the normalised question, so editing the
JSON and restarting updates answers in place without creating duplicates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from codebase_rag.errors import ConfigError
from codebase_rag.logging_setup import log_event
from codebase_rag.retrieval.tokenize import tokenize
from codebase_rag.storage.database import Database

_logger = logging.getLogger("codebase_rag.storage.faq")


@dataclass(frozen=True)
class Faq:
    faq_id: str
    question: str
    answer: str
    category: str
    position: int


def faq_id_for(question: str) -> str:
    normalized = " ".join(question.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


class FaqStore:
    def __init__(self, db: Database) -> None:
        self._db = db

    def seed_from_file(self, path: str | Path) -> int:
        source = Path(path)
        if not source.exists():
            log_event(_logger, "faq.seed_missing", level=logging.WARNING, path=str(source))
            return 0
        try:
            items = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid FAQ seed file {source}: {exc}") from exc
        if not isinstance(items, list):
            raise ConfigError(f"FAQ seed file {source} must contain a JSON list")

        rows = []
        for position, item in enumerate(items):
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            if not question or not answer:
                raise ConfigError(f"FAQ #{position} in {source} needs non-empty question and answer")
            rows.append(
                (
                    faq_id_for(question),
                    question,
                    answer,
                    str(item.get("category", "general")),
                    position,
                )
            )
        with self._db.connect() as conn:
            conn.executemany(
                """
                INSERT INTO faqs (faq_id, question, answer, category, position, active)
                VALUES (?, ?, ?, ?, ?, 1)
                ON CONFLICT(faq_id) DO UPDATE SET
                    answer = excluded.answer,
                    category = excluded.category,
                    position = excluded.position,
                    active = 1
                """,
                rows,
            )
        log_event(_logger, "faq.seeded", count=len(rows), path=str(source))
        return len(rows)

    def list_active(self) -> list[Faq]:
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT faq_id, question, answer, category, position FROM faqs "
                "WHERE active = 1 ORDER BY position, question"
            ).fetchall()
        return [_to_faq(row) for row in rows]

    def get(self, faq_id: str) -> Faq | None:
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT faq_id, question, answer, category, position FROM faqs "
                "WHERE faq_id = ? AND active = 1",
                (faq_id,),
            ).fetchone()
        return _to_faq(row) if row else None

    def best_match(self, question: str, *, threshold: float) -> tuple[Faq, float] | None:
        """Return the FAQ whose question shares the most terms with ``question``, if above threshold."""
        query_terms = set(tokenize(question))
        if not query_terms:
            return None
        best: tuple[Faq, float] | None = None
        for faq in self.list_active():
            faq_terms = set(tokenize(faq.question))
            if not faq_terms:
                continue
            score = len(query_terms & faq_terms) / len(query_terms | faq_terms)
            if best is None or score > best[1]:
                best = (faq, score)
        if best is None or best[1] < threshold:
            return None
        return best


def _to_faq(row: sqlite3.Row) -> Faq:
    return Faq(
        faq_id=row["faq_id"],
        question=row["question"],
        answer=row["answer"],
        category=row["category"],
        position=row["position"],
    )
