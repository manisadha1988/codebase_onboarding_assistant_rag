"""Tokenizer shared by indexing, lexical search, and the offline embedder.

Code-aware: splits ``snake_case`` and ``camelCase`` identifiers so that a query for
"user name" matches ``getUserName`` and ``user_name``, and applies light plural stemming.
"""

from __future__ import annotations

import re

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "this",
        "to",
        "we",
        "what",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
        "my",
        "me",
    }
)
_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*|[0-9]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")


def split_identifier(token: str) -> list[str]:
    spaced = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", token).replace("_", " ")
    return [part for part in spaced.split() if part]


def stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _IDENTIFIER_RE.finditer(text):
        raw = match.group(0)
        candidates = [raw.lower()]
        parts = split_identifier(raw)
        if len(parts) > 1:
            candidates.extend(part.lower() for part in parts)
        for candidate in candidates:
            normalized = stem(candidate)
            if len(normalized) > 1 and normalized not in _STOPWORDS:
                tokens.append(normalized)
    return tokens
