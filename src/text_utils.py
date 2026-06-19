"""Shared text tokenization used by the lexical (BM25) stage and tests."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")

# Minimal English stopword set — enough to denoise BM25 without a dependency.
_STOPWORDS = frozenset(
    """
    a an the and or of to in for with on at by from as is are was were be been
    this that these those it its their our we you i he she they them his her
    """.split()
)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Lowercase, extract alphanumeric tokens, optionally drop stopwords."""
    tokens = _TOKEN.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if t not in _STOPWORDS]
    return tokens
