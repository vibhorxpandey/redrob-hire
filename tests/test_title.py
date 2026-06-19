"""Tests for src.title — the 4-tier classifier and its rescue/demote rules."""

from __future__ import annotations

from src.io import Candidate
from src.title import classify, title_fit


def _cand(headline: str, summary: str = "", career: list[dict] | None = None) -> Candidate:
    return Candidate.model_validate(
        {
            "candidate_id": "T",
            "headline": headline,
            "summary": summary,
            "career_history": career or [],
        }
    )


def test_tier_a_ml_engineer() -> None:
    res = classify(_cand("Senior ML Engineer at Acme"))
    assert res.tier == "A"
    assert res.fit == 1.0


def test_tier_a_applied_scientist() -> None:
    assert classify(_cand("Applied Scientist")).fit == 1.0


def test_tier_d_marketing_manager_is_zero() -> None:
    res = classify(_cand("Marketing Manager"))
    assert res.tier == "D"
    assert res.fit == 0.0


def test_tier_d_keyword_stuffer_stays_zero() -> None:
    # D-tier title but summary stuffed with ML keywords — must NOT be rescued.
    res = classify(
        _cand(
            "Graphic Designer",
            summary="machine learning embeddings RAG FAISS retrieval ranking",
        )
    )
    assert res.fit == 0.0


def test_tier_b_requires_ml_evidence() -> None:
    with_ev = _cand(
        "Senior Software Engineer",
        career=[{"title": "SWE", "description": "built search ranking and retrieval with embeddings"}],
    )
    res = classify(with_ev)
    assert res.tier == "B"
    assert res.fit == 0.55


def test_tier_b_title_without_evidence_demotes_to_c() -> None:
    res = classify(_cand("Software Engineer", summary="built CRUD web apps"))
    assert res.tier == "C"
    assert res.fit == 0.30


def test_java_developer_rescued_by_ml_pivot() -> None:
    res = classify(
        _cand(
            "Java Developer",
            career=[{"title": "Java Developer", "description": "pivoted to NLP and machine learning ranking"}],
        )
    )
    assert res.tier == "B"
    assert res.fit == 0.55


def test_java_developer_without_pivot_is_d() -> None:
    res = classify(_cand("Java Developer", summary="spring boot microservices"))
    assert res.fit == 0.0


def test_tier_c_data_engineer() -> None:
    assert classify(_cand("Data Engineer", summary="ETL pipelines")).fit == 0.30


def test_title_fit_accessor_matches_classify() -> None:
    c = _cand("NLP Engineer")
    assert title_fit(c) == classify(c).fit
