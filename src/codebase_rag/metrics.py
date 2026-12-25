"""Dependency-free Prometheus metrics (counters and histograms) with a text exposition renderer.

Kept in-house so the service has no mandatory metrics dependency. If you already run
prometheus_client, swap the registry here and leave call sites unchanged.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

_DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


class _Metric:
    kind = "untyped"

    def __init__(self, name: str, help_text: str, labelnames: Sequence[str]) -> None:
        self.name = name
        self.help = help_text
        self.labelnames = tuple(labelnames)
        self._lock = threading.Lock()

    def _key(self, labels: Mapping[str, Any]) -> tuple[str, ...]:
        if set(labels) != set(self.labelnames):
            raise ValueError(f"{self.name} expects labels {self.labelnames}, got {sorted(labels)}")
        return tuple(str(labels[name]) for name in self.labelnames)

    def _labels(self, key: tuple[str, ...], extra: Sequence[tuple[str, str]] = ()) -> str:
        pairs = [*zip(self.labelnames, key, strict=True), *extra]
        if not pairs:
            return ""
        return "{" + ",".join(f'{k}="{_escape(v)}"' for k, v in pairs) + "}"

    def samples(self) -> list[str]:  # pragma: no cover - overridden
        raise NotImplementedError


class Counter(_Metric):
    kind = "counter"

    def __init__(self, name: str, help_text: str, labelnames: Sequence[str]) -> None:
        super().__init__(name, help_text, labelnames)
        self._values: dict[tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def value(self, **labels: str) -> float:
        with self._lock:
            return self._values.get(self._key(labels), 0.0)

    def samples(self) -> list[str]:
        with self._lock:
            items = sorted(self._values.items())
        return [f"{self.name}{self._labels(key)} {value}" for key, value in items]


class Histogram(_Metric):
    kind = "histogram"

    def __init__(
        self,
        name: str,
        help_text: str,
        labelnames: Sequence[str],
        buckets: Sequence[float] = _DEFAULT_BUCKETS,
    ) -> None:
        super().__init__(name, help_text, labelnames)
        self._buckets = tuple(sorted(buckets))
        # key -> [cumulative bucket counts, sum, count]
        self._state: dict[tuple[str, ...], list[Any]] = {}

    def observe(self, value: float, **labels: str) -> None:
        key = self._key(labels)
        with self._lock:
            state = self._state.setdefault(key, [[0] * len(self._buckets), 0.0, 0])
            for index, bound in enumerate(self._buckets):
                if value <= bound:
                    state[0][index] += 1
            state[1] += value
            state[2] += 1

    def count(self, **labels: str) -> int:
        with self._lock:
            state = self._state.get(self._key(labels))
            return int(state[2]) if state else 0

    def samples(self) -> list[str]:
        with self._lock:
            items = sorted(self._state.items())
        lines: list[str] = []
        for key, (counts, total, count) in items:
            for bound, bucket_count in zip(self._buckets, counts, strict=True):
                labels = self._labels(key, [("le", format(bound, "g"))])
                lines.append(f"{self.name}_bucket{labels} {bucket_count}")
            lines.append(f"{self.name}_bucket{self._labels(key, [('le', '+Inf')])} {count}")
            lines.append(f"{self.name}_sum{self._labels(key)} {total}")
            lines.append(f"{self.name}_count{self._labels(key)} {count}")
        return lines


class MetricsRegistry:
    def __init__(self) -> None:
        self._metrics: dict[str, _Metric] = {}
        self._lock = threading.Lock()

    def counter(self, name: str, help_text: str, labelnames: Sequence[str] = ()) -> Counter:
        metric = self._get_or_create(Counter, name, help_text, labelnames)
        assert isinstance(metric, Counter)
        return metric

    def histogram(
        self,
        name: str,
        help_text: str,
        labelnames: Sequence[str] = (),
        buckets: Sequence[float] = _DEFAULT_BUCKETS,
    ) -> Histogram:
        metric = self._get_or_create(Histogram, name, help_text, labelnames, buckets=buckets)
        assert isinstance(metric, Histogram)
        return metric

    def _get_or_create(
        self,
        cls: type[_Metric],
        name: str,
        help_text: str,
        labelnames: Sequence[str],
        **options: Any,
    ) -> _Metric:
        with self._lock:
            existing = self._metrics.get(name)
            if existing is not None:
                if not isinstance(existing, cls):
                    raise ValueError(f"{name} already registered as {existing.kind}")
                return existing
            metric = cls(name, help_text, labelnames, **options)
            self._metrics[name] = metric
            return metric

    def render(self) -> str:
        with self._lock:
            metrics = list(self._metrics.values())
        lines: list[str] = []
        for metric in metrics:
            lines.append(f"# HELP {metric.name} {metric.help}")
            lines.append(f"# TYPE {metric.name} {metric.kind}")
            lines.extend(metric.samples())
        return "\n".join(lines) + "\n"


REGISTRY = MetricsRegistry()

HTTP_REQUESTS = REGISTRY.counter(
    "rag_http_requests_total", "HTTP requests by method, route and status.", ("method", "route", "status")
)
HTTP_LATENCY = REGISTRY.histogram("rag_http_request_seconds", "HTTP request latency by route.", ("route",))
CHAT_REQUESTS = REGISTRY.counter(
    "rag_chat_requests_total", "Chat requests by routed intent and outcome.", ("intent", "outcome")
)
CHAT_LATENCY = REGISTRY.histogram(
    "rag_chat_latency_seconds", "End-to-end chat latency by intent.", ("intent",)
)
INGEST_RUNS = REGISTRY.counter("rag_ingest_runs_total", "Ingestion runs by terminal status.", ("status",))
LLM_CALLS = REGISTRY.counter(
    "rag_llm_calls_total", "LLM calls by provider and outcome.", ("provider", "outcome")
)
