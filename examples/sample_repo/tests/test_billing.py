from datetime import date

import pytest
from app.services.billing import create_invoice, prorate


def test_prorate_full_period_returns_full_price():
    start, end = date(2025, 1, 1), date(2025, 2, 1)
    assert prorate(3000, start, end, start, end) == 3000


def test_prorate_half_period_returns_half_price():
    assert prorate(3000, date(2025, 1, 16), date(2025, 2, 1), date(2025, 1, 1), date(2025, 2, 1)) == 1500


def test_create_invoice_applies_minimum_amount():
    invoice = create_invoice("c1", 10, date(2025, 1, 1), date(2025, 2, 1), discount_percent=50)
    assert invoice.amount_cents >= 50


def test_create_invoice_rejects_bad_discount():
    with pytest.raises(ValueError):
        create_invoice("c1", 1000, date(2025, 1, 1), date(2025, 2, 1), discount_percent=150)
