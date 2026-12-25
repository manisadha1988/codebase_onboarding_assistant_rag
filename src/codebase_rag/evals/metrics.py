"""Pure metric functions. No I/O, so each one is unit-testable in isolation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def dedupe_in_order(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


def recall_at_k(expected: Sequence[str], retrieved: Sequence[str]) -> float:
    """Fraction of expected files that appear in the retrieved list."""
    if not expected:
        return 1.0
    found = set(retrieved)
    return sum(1 for path in expected if path in found) / len(expected)


def reciprocal_rank(expected: Sequence[str], retrieved: Sequence[str]) -> float:
    """1 / rank of the first expected file in the retrieved list (0 if none)."""
    if not expected:
        return 1.0
    expected_set = set(expected)
    for rank, path in enumerate(retrieved, start=1):
        if path in expected_set:
            return 1.0 / rank
    return 0.0


def term_coverage(terms: Sequence[str], haystack: str) -> float:
    if not terms:
        return 1.0
    lowered = haystack.lower()
    return sum(1 for term in terms if term.lower() in lowered) / len(terms)


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile. Returns 0.0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
