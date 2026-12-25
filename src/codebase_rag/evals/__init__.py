"""Offline evaluation: golden datasets, metrics, and a CI-gateable runner."""

from codebase_rag.evals.dataset import EvalCase, EvalDataset, load_dataset
from codebase_rag.evals.runner import EvalReport, EvalRunner, write_report

__all__ = ["EvalCase", "EvalDataset", "EvalReport", "EvalRunner", "load_dataset", "write_report"]
