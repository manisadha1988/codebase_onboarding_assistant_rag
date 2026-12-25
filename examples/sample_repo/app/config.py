"""Application settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    currency: str
    minimum_invoice_cents: int
    database_path: str


def load_settings() -> Settings:
    return Settings(
        currency=os.getenv("BILLING_CURRENCY", "USD"),
        minimum_invoice_cents=int(os.getenv("BILLING_MIN_INVOICE_CENTS", "50")),
        database_path=os.getenv("BILLING_DB_PATH", "billing.db"),
    )


settings = load_settings()
