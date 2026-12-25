"""Invoice creation and proration for subscription plans."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from app.config import settings


@dataclass(frozen=True)
class Invoice:
    customer_id: str
    amount_cents: int
    currency: str
    period_start: date
    period_end: date


def days_between(start: date, end: date) -> int:
    """Billable days from start (inclusive) to end (exclusive)."""
    return (end - start).days


def prorate(
    monthly_cents: int,
    used_start: date,
    used_end: date,
    billing_start: date,
    billing_end: date,
) -> int:
    """Price for the overlap between a usage window and a billing period, in cents.

    The monthly price is multiplied by the days the customer is billed inside the period,
    divided by the total days in that period, and rounded to the nearest cent.
    """
    total_days = days_between(billing_start, billing_end)
    if total_days <= 0:
        raise ValueError("billing period must be non-empty")

    overlap_start = max(used_start, billing_start)
    overlap_end = min(used_end, billing_end)
    used_days = days_between(overlap_start, overlap_end) if overlap_end > overlap_start else 0
    return round(monthly_cents * used_days / total_days)


def create_invoice(
    customer_id: str,
    plan_price_cents: int,
    period_start: date,
    period_end: date,
    *,
    discount_percent: int = 0,
) -> Invoice:
    """Build an invoice. Discounts apply first; the minimum invoice amount applies last."""
    if not 0 <= discount_percent <= 100:
        raise ValueError("discount_percent must be between 0 and 100")

    discounted = round(plan_price_cents * (100 - discount_percent) / 100)
    amount = max(discounted, settings.minimum_invoice_cents)
    return Invoice(
        customer_id=customer_id,
        amount_cents=amount,
        currency=settings.currency,
        period_start=period_start,
        period_end=period_end,
    )
