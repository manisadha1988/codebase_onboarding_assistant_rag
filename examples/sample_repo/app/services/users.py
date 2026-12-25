"""Customer plan management. Plan changes are billed as a prorated difference."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from app.services.billing import prorate

PLAN_PRICES_CENTS: dict[str, int] = {
    "starter": 1900,
    "pro": 4900,
    "enterprise": 19900,
}


@dataclass
class Customer:
    customer_id: str
    email: str
    plan: str


class UnknownPlanError(ValueError):
    pass


def change_plan(
    customer: Customer,
    new_plan: str,
    *,
    change_date: date,
    period_start: date,
    period_end: date,
) -> int:
    """Switch plans mid-period. Returns the net charge in cents (negative means a credit).

    The customer is credited for the unused part of the old plan and charged for the rest of the
    period on the new plan. Both legs use ``prorate`` so the rounding is identical.
    """
    if new_plan not in PLAN_PRICES_CENTS:
        raise UnknownPlanError(f"unknown plan: {new_plan}")
    old_price = PLAN_PRICES_CENTS[customer.plan]
    new_price = PLAN_PRICES_CENTS[new_plan]

    remaining_old = prorate(old_price, change_date, period_end, period_start, period_end)
    remaining_new = prorate(new_price, change_date, period_end, period_start, period_end)
    customer.plan = new_plan
    return remaining_new - remaining_old
