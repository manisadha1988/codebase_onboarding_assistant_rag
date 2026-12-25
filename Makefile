PYTHON ?= python
PIP ?= $(PYTHON) -m pip

.PHONY: help install lint format typecheck test eval ingest-sample serve check clean

help:
	@echo "install        Install the package with dev extras (editable)"
	@echo "lint           Run ruff lint and format checks"
	@echo "format         Apply ruff formatting and safe fixes"
	@echo "typecheck      Run mypy on src/"
	@echo "test           Run the pytest suite"
	@echo "ingest-sample  Index examples/sample_repo into data/rag.db"
	@echo "eval           Run the golden eval set and enforce quality gates"
	@echo "serve          Start the API and chat UI on http://127.0.0.1:8000"
	@echo "check          lint + typecheck + test + eval (what CI runs)"

install:
	$(PIP) install -e ".[dev]"

lint:
	ruff check src tests examples
	ruff format --check src tests examples

format:
	ruff format src tests examples
	ruff check --fix src tests examples

typecheck:
	mypy src

test:
	pytest

ingest-sample:
	$(PYTHON) -m codebase_rag ingest --local examples/sample_repo

eval:
	$(PYTHON) -m codebase_rag eval --enforce

serve:
	$(PYTHON) -m codebase_rag serve

check: lint typecheck test eval

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info data/*.db* reports/*.json
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
