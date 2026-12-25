"""Eval runner: executes a dataset through the real orchestrator and scores the results.

It exercises the same code path as the API (routing, retrieval, agents, verifier), so the
numbers reflect production behaviour, not a parallel reimplementation. Results are written
to a JSON report, and threshold checks make the runner usable as a CI gate.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from codebase_rag.agents import ChatAnswer, Orchestrator
from codebase_rag.config import EvalSettings
from codebase_rag.evals.dataset import EvalCase, EvalDataset
from codebase_rag.evals.metrics import (
    dedupe_in_order,
    mean,
    percentile,
    recall_at_k,
    reciprocal_rank,
    term_coverage,
)


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    expected_intent: str
    actual_intent: str
    intent_correct: bool
    retrieved_paths: list[str]
    expected_paths: list[str]
    recall: float | None
    reciprocal_rank: float | None
    term_coverage: float
    grounded: bool
    warnings: list[str]
    latency_ms: float


@dataclass(frozen=True)
class EvalReport:
    dataset: str
    repo_id: str
    generated_at: str
    summary: dict[str, Any]
    thresholds: dict[str, float]
    failures: list[str]
    cases: list[CaseResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "repo_id": self.repo_id,
            "generated_at": self.generated_at,
            "passed": self.passed,
            "summary": self.summary,
            "thresholds": self.thresholds,
            "failures": self.failures,
            "cases": [asdict(case) for case in self.cases],
        }


class EvalRunner:
    def __init__(self, orchestrator: Orchestrator, thresholds: EvalSettings) -> None:
        self._orchestrator = orchestrator
        self._thresholds = thresholds

    def run(self, dataset: EvalDataset, *, repo_id: str) -> EvalReport:
        results = [self._run_case(case, repo_id) for case in dataset.cases]
        summary = _summarize(results)
        failures = self._check_thresholds(summary)
        return EvalReport(
            dataset=dataset.name,
            repo_id=repo_id,
            generated_at=datetime.now(tz=UTC).isoformat(timespec="seconds"),
            summary=summary,
            thresholds=self._threshold_values(),
            failures=failures,
            cases=results,
        )

    def _run_case(self, case: EvalCase, repo_id: str) -> CaseResult:
        answer: ChatAnswer = self._orchestrator.answer(
            question=case.question, repo_id=repo_id, request_id=f"eval-{case.id}"
        )
        retrieved = dedupe_in_order(source.path for source in answer.sources)
        has_retrieval_expectations = bool(case.expected_paths)
        # Score against the evidence the model received, not the truncated UI snippets.
        haystack = "\n".join([answer.answer, answer.context])
        return CaseResult(
            case_id=case.id,
            expected_intent=case.intent,
            actual_intent=answer.intent.value,
            intent_correct=answer.intent.value == case.intent,
            retrieved_paths=retrieved,
            expected_paths=list(case.expected_paths),
            recall=recall_at_k(case.expected_paths, retrieved) if has_retrieval_expectations else None,
            reciprocal_rank=reciprocal_rank(case.expected_paths, retrieved)
            if has_retrieval_expectations
            else None,
            term_coverage=term_coverage(case.expected_terms, haystack),
            grounded=answer.grounded,
            warnings=list(answer.warnings),
            latency_ms=answer.latency_ms,
        )

    def _threshold_values(self) -> dict[str, float]:
        cfg = self._thresholds
        return {
            "min_intent_accuracy": cfg.min_intent_accuracy,
            "min_hit_rate": cfg.min_hit_rate,
            "min_mrr": cfg.min_mrr,
            "min_grounded_rate": cfg.min_grounded_rate,
        }

    def _check_thresholds(self, summary: dict[str, Any]) -> list[str]:
        checks = [
            ("intent_accuracy", self._thresholds.min_intent_accuracy),
            ("hit_rate", self._thresholds.min_hit_rate),
            ("mrr", self._thresholds.min_mrr),
            ("grounded_rate", self._thresholds.min_grounded_rate),
        ]
        failures = []
        for metric, minimum in checks:
            value = summary.get(metric)
            if value is not None and value < minimum:
                failures.append(f"{metric}={value:.3f} is below the minimum {minimum:.3f}")
        return failures


def _summarize(results: list[CaseResult]) -> dict[str, Any]:
    retrieval = [r for r in results if r.recall is not None]
    latencies = [r.latency_ms for r in results]
    return {
        "cases": len(results),
        "intent_accuracy": mean([1.0 if r.intent_correct else 0.0 for r in results]),
        "hit_rate": mean([1.0 if r.recall and r.recall > 0 else 0.0 for r in retrieval])
        if retrieval
        else None,
        "mean_recall": mean([r.recall or 0.0 for r in retrieval]) if retrieval else None,
        "mrr": mean([r.reciprocal_rank or 0.0 for r in retrieval]) if retrieval else None,
        "term_coverage": mean([r.term_coverage for r in results]),
        "grounded_rate": mean([1.0 if r.grounded else 0.0 for r in results]),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
    }


def write_report(report: EvalReport, report_dir: str | Path) -> Path:
    directory = Path(report_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    target = directory / f"eval-{stamp}.json"
    target.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return target
