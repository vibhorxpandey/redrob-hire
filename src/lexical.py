"""Stage-2 lexical retrieval with BM25 (rank-bm25, pure Python).

Builds a BM25 index over each candidate's headline + summary + career
descriptions and scores them against the JD query bank. Deterministic: scores
depend only on the corpus and query.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .config import load_yaml
from .io import Candidate
from .text_utils import tokenize

logger = logging.getLogger(__name__)


def jd_query_tokens() -> list[str]:
    """Flatten the JD sub-query bank into a single BM25 query token list."""
    cfg = load_yaml("jd_queries.yaml")
    joined = " ".join(cfg["queries"])
    return tokenize(joined)


@dataclass
class LexicalIndex:
    """A BM25 index over a fixed candidate corpus (positional by list order)."""

    bm25: BM25Okapi
    n_docs: int

    @classmethod
    def build(cls, candidates: list[Candidate]) -> "LexicalIndex":
        corpus = [tokenize(c.lexical_text()) for c in candidates]
        # rank-bm25 requires at least one non-empty doc; guard empties.
        corpus = [doc if doc else ["_empty_"] for doc in corpus]
        return cls(bm25=BM25Okapi(corpus), n_docs=len(corpus))

    def scores(self, query_tokens: list[str] | None = None) -> np.ndarray:
        """Raw BM25 score per document, in corpus order."""
        if query_tokens is None:
            query_tokens = jd_query_tokens()
        raw = self.bm25.get_scores(query_tokens)
        return np.asarray(raw, dtype=np.float64)

    def normalized_scores(self, query_tokens: list[str] | None = None) -> np.ndarray:
        """Min-max normalized BM25 scores in [0, 1] (all-zero -> all-zero)."""
        raw = self.scores(query_tokens)
        lo, hi = float(raw.min()), float(raw.max())
        if hi <= lo:
            return np.zeros_like(raw)
        return (raw - lo) / (hi - lo)

    def top_k_indices(self, k: int, query_tokens: list[str] | None = None) -> list[int]:
        """Indices of the top-k documents by BM25 score (descending, stable)."""
        raw = self.scores(query_tokens)
        k = min(k, self.n_docs)
        # argsort descending; ties broken by ascending index for determinism.
        order = np.lexsort((np.arange(self.n_docs), -raw))
        return order[:k].tolist()
