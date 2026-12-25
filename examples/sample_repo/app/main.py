"""Entry point. Wires settings and repositories together, then starts the service."""

from __future__ import annotations

from app.config import settings
from app.repositories.invoice_repo import InvoiceRepository


def build_repository() -> InvoiceRepository:
    return InvoiceRepository(settings.database_path)


def main() -> None:
    repo = build_repository()
    print(f"billing service ready, database={settings.database_path}, invoices={len(repo.for_customer('*'))}")


if __name__ == "__main__":
    main()
