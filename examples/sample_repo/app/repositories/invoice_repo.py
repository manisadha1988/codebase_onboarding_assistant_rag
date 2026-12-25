"""SQLite persistence for invoices."""

from __future__ import annotations

import sqlite3
from datetime import date

from app.services.billing import Invoice


class InvoiceRepository:
    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS invoices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT NOT NULL,
                amount_cents INTEGER NOT NULL,
                currency TEXT NOT NULL,
                period_start TEXT NOT NULL,
                period_end TEXT NOT NULL
            )
            """
        )

    def save(self, invoice: Invoice) -> int:
        cursor = self._conn.execute(
            "INSERT INTO invoices (customer_id, amount_cents, currency, period_start, period_end) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                invoice.customer_id,
                invoice.amount_cents,
                invoice.currency,
                invoice.period_start.isoformat(),
                invoice.period_end.isoformat(),
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid or 0)

    def for_customer(self, customer_id: str) -> list[Invoice]:
        rows = self._conn.execute(
            "SELECT customer_id, amount_cents, currency, period_start, period_end "
            "FROM invoices WHERE customer_id = ? ORDER BY id",
            (customer_id,),
        ).fetchall()
        return [
            Invoice(
                customer_id=row[0],
                amount_cents=row[1],
                currency=row[2],
                period_start=date.fromisoformat(row[3]),
                period_end=date.fromisoformat(row[4]),
            )
            for row in rows
        ]
