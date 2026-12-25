"""HTTP-facing handlers. They validate input and delegate to services; they never touch SQL."""

from __future__ import annotations

from datetime import date
from typing import Any

from app.repositories.invoice_repo import InvoiceRepository
from app.services.billing import create_invoice


class BadRequest(ValueError):
    pass


def create_invoice_handler(payload: dict[str, Any], repo: InvoiceRepository) -> dict[str, Any]:
    """POST /invoices: validate the payload, build the invoice, persist it, return its id."""
    try:
        customer_id = str(payload["customer_id"])
        plan_price_cents = int(payload["plan_price_cents"])
        period_start = date.fromisoformat(payload["period_start"])
        period_end = date.fromisoformat(payload["period_end"])
        discount = int(payload.get("discount_percent", 0))
    except (KeyError, ValueError, TypeError) as exc:
        raise BadRequest(f"invalid invoice payload: {exc}") from exc

    invoice = create_invoice(
        customer_id,
        plan_price_cents,
        period_start,
        period_end,
        discount_percent=discount,
    )
    invoice_id = repo.save(invoice)
    return {"id": invoice_id, "amount_cents": invoice.amount_cents, "currency": invoice.currency}
