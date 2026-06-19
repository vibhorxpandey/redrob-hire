"""Tests for retrieval stages. BM25 runs fully; the dense/cross-encoder numpy
math is tested without loading any model."""

from __future__ import annotations

import numpy as np

from src.dense import DenseIndex
from src.io import Candidate
from src.lexical import LexicalIndex, jd_query_tokens
from src.reranker import normalize_scores


def _cand(cid: str, headline: str, summary: str = "") -> Candidate:
    return Candidate.model_validate(
        {"candidate_id": cid, "headline": headline, "summary": summary}
    )


def test_bm25_ranks_relevant_first() -> None:
    cands = [
        _cand("A", "Senior AI Engineer", "embeddings retrieval ranking RAG information retrieval vector search"),
        _cand("B", "Marketing Manager", "brand campaigns social media growth"),
        _cand("C", "ML Engineer", "learning to rank search relevance recommendation embeddings"),
    ]
    idx = LexicalIndex.build(cands)
    top = idx.top_k_indices(2, jd_query_tokens())
    assert 1 not in top  # marketing manager excluded from top-2


def test_bm25_normalized_in_unit_interval() -> None:
    cands = [
        _cand("A", "AI Engineer", "embeddings retrieval ranking"),
        _cand("B", "Cook", "recipes kitchen"),
    ]
    idx = LexicalIndex.build(cands)
    norm = idx.normalized_scores(jd_query_tokens())
    assert norm.min() >= 0.0 and norm.max() <= 1.0


def test_bm25_handles_empty_documents() -> None:
    cands = [_cand("A", "", ""), _cand("B", "AI Engineer", "retrieval embeddings")]
    idx = LexicalIndex.build(cands)
    scores = idx.scores(jd_query_tokens())
    assert scores.shape == (2,)


def test_dense_maxpool_scoring() -> None:
    # 2 candidates, 2 JD queries, 3-dim normalized vectors.
    cand_emb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    jd_emb = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    idx = DenseIndex(cand_emb, ["A", "B"], jd_emb)
    scores = idx.maxpool_scores()
    # candidate A aligns perfectly with query 0 -> ~1.0; B aligns with neither -> 0.
    assert scores[0] > 0.99
    assert scores[1] == 0.0
    assert set(idx.id_to_score()) == {"A", "B"}


def test_dense_index_length_mismatch_raises(tmp_path) -> None:
    import pytest

    np.save(tmp_path / "candidate_embeddings.npy", np.zeros((2, 3), dtype=np.float32))
    np.save(tmp_path / "jd_query_embeddings.npy", np.zeros((1, 3), dtype=np.float32))
    (tmp_path / "candidate_ids.txt").write_text("only_one_id\n", encoding="utf-8")
    with pytest.raises(ValueError):
        DenseIndex.load(tmp_path)


def test_reranker_normalize() -> None:
    out = normalize_scores(np.array([1.0, 2.0, 3.0]))
    assert out[0] == 0.0 and out[-1] == 1.0
    # constant input -> neutral 0.5
    const = normalize_scores(np.array([0.7, 0.7]))
    assert np.allclose(const, 0.5)
