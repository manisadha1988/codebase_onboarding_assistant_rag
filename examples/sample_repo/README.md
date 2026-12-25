# Shop Billing Service (sample)

A small billing service used to demonstrate the onboarding assistant. It is plain Python with
no web framework, so it runs anywhere.

## Layout

- `app/main.py` - composition root: wires settings, repository and services, then starts the service.
- `app/config.py` - reads settings from environment variables.
- `app/api/routes.py` - HTTP-facing handlers. They validate payloads and call the service layer.
- `app/services/billing.py` - invoice creation and proration.
- `app/services/users.py` - customer plan changes.
- `app/repositories/invoice_repo.py` - persists invoices in SQLite.
- `tests/` - pytest suite.

## Running

    python -m app.main
    pytest
