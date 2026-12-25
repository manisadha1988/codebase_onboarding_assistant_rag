"""Line-aware chunking.

Chunks are built from whole lines, prefer to break at blank lines or top-level
definitions, and overlap slightly so a definition split across a boundary is still
retrievable. Lines longer than ``max_chars`` are hard-split (they share a line number).
"""

from __future__ import annotations

from dataclasses import dataclass

_BOUNDARY_PREFIXES = (
    "def ",
    "async def ",
    "class ",
    "function ",
    "export ",
    "func ",
    "fn ",
    "impl ",
    "## ",
    "### ",
    "# ",
)
_MIN_LINES_FOR_BOUNDARY_SEARCH = 8


@dataclass(frozen=True)
class TextChunk:
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    text: str


def chunk_text(text: str, *, max_chars: int = 1500, overlap_lines: int = 4) -> list[TextChunk]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if overlap_lines < 0:
        raise ValueError("overlap_lines must be non-negative")

    rows = _explode_long_lines(text.splitlines(), max_chars)
    chunks: list[TextChunk] = []
    start = 0
    total = len(rows)
    while start < total:
        size = 0
        end = start
        while end < total:
            cost = len(rows[end][1]) + 1
            if end > start and size + cost > max_chars:
                break
            size += cost
            end += 1

        end = _prefer_boundary(rows, start, end)
        body = "\n".join(line for _, line in rows[start:end])
        if body.strip():
            chunks.append(TextChunk(rows[start][0], rows[end - 1][0], body))
        if end >= total:
            break
        start = max(end - overlap_lines, start + 1)
    return chunks


def _prefer_boundary(rows: list[tuple[int, str]], start: int, end: int) -> int:
    """Move the cut to a nearby boundary in the second half of the window, if one exists."""
    if end >= len(rows) or end - start < _MIN_LINES_FOR_BOUNDARY_SEARCH:
        return end
    midpoint = start + (end - start) // 2
    for index in range(end - 1, midpoint, -1):
        if _is_boundary(rows[index][1]):
            return index
    return end


def _is_boundary(line: str) -> bool:
    if not line.strip():
        return True
    return line.startswith(_BOUNDARY_PREFIXES)


def _explode_long_lines(lines: list[str], max_chars: int) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for number, line in enumerate(lines, start=1):
        if len(line) <= max_chars:
            rows.append((number, line))
            continue
        rows.extend((number, line[offset : offset + max_chars]) for offset in range(0, len(line), max_chars))
    return rows
