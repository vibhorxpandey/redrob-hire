"""Smoke tests for src.score.score_candidate — the single-candidate wrapper the
Lemma scorer agent calls. Verifies the dict contract, that a strong AI profile
outranks a keyword-stuffing Tier-D profile, that structural honeypots flag, and
that free-text and JSON-string inputs are accepted. ML backends are optional:
the cross-encoder degrades to neutral, so these tests run without torch."""

from __future__ import annotations

import json
from datetime import date

from src.io import load_candidates
from src.score import score_candidate

AS_OF = date(2026, 6, 19)
SAMPLE = "tests/fixtures/synthetic_sample.json"
JD = "Senior AI Engineer: information retrieval, semantic search, learning-to-rank, RAG, embeddings, cross-encoder reranking."


def _by_id() -> dict:
    return {c.candidate_id: c for c in load_candidates(SAMPLE)}


def test_dict_contract() -> None:
    res = score_candidate(_by_id()["AI001"], JD, as_of=AS_OF)
    for key in (
        "candidate_id",
        "score",
        "score_breakdown",
        "honeypot_flag",
        "honeypot_reason",
        "honeypot_flags",
        "reasoning",
    ):
        assert key in res
    assert 0.0 <= res["score"] <= 1.0
    assert isinstance(res["honeypot_flag"], bool)
    # The whole payload must be JSON-serializable (it is stored in a Lemma row).
    json.dumps(res)


def test_strong_ai_beats_keyword_stuffer() -> None:
    cands = _by_id()
    strong = score_candidate(cands["AI001"], JD, as_of=AS_OF)
    stuffer = score_candidate(cands["D001"], JD, as_of=AS_OF)
    assert strong["score"] > stuffer["score"]
    assert stuffer["score_breakdown"]["title_fit"] == 0.0


def test_genuine_candidate_not_flagged() -> None:
    res = score_candidate(_by_id()["AI001"], JD, as_of=AS_OF)
    assert res["honeypot_flag"] is False
    assert res["honeypot_reason"] == ""


def test_multi_flag_honeypot_is_flagged() -> None:
    # A fabricated profile: huge tenure vs. low experience (rule1), no real
    # tenure recorded (rule4), and an impossible education span (rule5).
    fake = {
        "candidate_id": "FAKE001",
        "headline": "AI Engineer",
        "summary": "embeddings retrieval ranking RAG",
        "years_of_experience": 2,
        "career_history": [
            {"title": "ML Engineer", "company": "Acme", "duration_months": 0, "start_date": "2024-01-01"}
        ],
        "education": [{"institution": "X", "tier": "tier_2", "start_year": 2008, "end_year": 2020}],
    }
    res = score_candidate(fake, JD, as_of=AS_OF)
    assert res["honeypot_flag"] is True
    assert res["honeypot_n_flags"] >= 2
    assert res["honeypot_reason"]


def test_accepts_free_text_and_json_string() -> None:
    text_res = score_candidate("Senior AI Engineer with RAG and retrieval experience.", JD, as_of=AS_OF)
    assert 0.0 <= text_res["score"] <= 1.0
    json_res = score_candidate(json.dumps({"headline": "AI Engineer", "summary": "retrieval"}), JD, as_of=AS_OF)
    assert json_res["candidate_id"] == "CAND_INTAKE"
