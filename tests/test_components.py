"""Tests for the rule-based component scorers: skills, career, behavioral,
location, education."""

from __future__ import annotations

from datetime import date

from src.behavioral import behavioral_composite, evaluate as behav_eval
from src.career import career_trajectory, evaluate as career_eval
from src.education import education_tier
from src.io import Candidate
from src.location import evaluate as loc_eval, location_score
from src.skills import evaluate as skill_eval, skills_depth_weighted

AS_OF = date(2026, 6, 19)


def _cand(**kw) -> Candidate:
    base = {"candidate_id": "C"}
    base.update(kw)
    return Candidate.model_validate(base)


# ----------------------------- skills ------------------------------------

def test_skills_trust_kills_unendorsed_short_skill() -> None:
    stuffed = _cand(
        skills=[
            {"name": "Embeddings", "proficiency": "expert", "endorsements": 0, "duration_months": 1},
            {"name": "FAISS", "proficiency": "expert", "endorsements": 0, "duration_months": 1},
        ]
    )
    assert skills_depth_weighted(stuffed) < 0.05


def test_skills_genuine_core_scores_well() -> None:
    real = _cand(
        skills=[
            {"name": "Embeddings", "proficiency": "expert", "endorsements": 25, "duration_months": 40},
            {"name": "Information Retrieval", "proficiency": "expert", "endorsements": 20, "duration_months": 36},
            {"name": "RAG", "proficiency": "advanced", "endorsements": 12, "duration_months": 24},
        ]
    )
    assert skills_depth_weighted(real) > 0.3


def test_skills_negative_bank_subtracts() -> None:
    res = skill_eval(
        _cand(
            skills=[
                {"name": "OpenCV", "proficiency": "expert", "endorsements": 30, "duration_months": 40},
                {"name": "Object Detection", "proficiency": "expert", "endorsements": 30, "duration_months": 40},
            ]
        )
    )
    assert res.negative_hits
    assert res.score == 0.0  # clipped at zero


def test_skills_clipped_to_unit_interval() -> None:
    huge = _cand(
        skills=[
            {"name": n, "proficiency": "expert", "endorsements": 50, "duration_months": 60}
            for n in ["Embeddings", "FAISS", "RAG", "BM25", "NDCG", "MRR", "Vector Search"]
        ]
    )
    assert 0.0 <= skills_depth_weighted(huge) <= 1.0


# ----------------------------- career ------------------------------------

def test_career_ml_arc_boosts() -> None:
    c = _cand(
        career_history=[
            {"title": "ML Engineer", "company": "Acme", "description": "ranking retrieval embeddings"}
        ]
    )
    assert career_trajectory(c) == 1.0  # 0.5 + 0.3 + 0.2


def test_career_consulting_only_penalized() -> None:
    c = _cand(
        career_history=[
            {"title": "Software Engineer", "company": "Infosys", "description": "client delivery"},
            {"title": "Systems Engineer", "company": "TCS", "description": "support"},
        ]
    )
    res = career_eval(c)
    assert res.consulting_only
    assert res.score < 0.5


def test_career_non_ic_manager_penalty() -> None:
    c = _cand(
        career_history=[
            {"title": "Engineering Manager", "company": "Acme", "description": "led roadmap and people"}
        ]
    )
    res = career_eval(c)
    assert res.non_ic_penalty


# --------------------------- behavioral ----------------------------------

def test_behavioral_in_unit_interval() -> None:
    c = _cand(
        last_active_date="2026-06-10",
        recruiter_response_rate=0.7,
        profile_completeness_score=90,
        open_to_work_flag=True,
        notice_period_days=30,
        github_activity_score=70,
        interview_completion_rate=0.8,
    )
    assert 0.0 < behavioral_composite(c, AS_OF) <= 1.0


def test_behavioral_unknown_github_uses_half() -> None:
    c = _cand(github_activity_score=-1)
    assert behav_eval(c, AS_OF).b6_github == 0.5


def test_behavioral_recency_decays_with_inactivity() -> None:
    fresh = _cand(last_active_date="2026-06-18")
    stale = _cand(last_active_date="2025-06-18")
    assert behav_eval(fresh, AS_OF).b1_recency > behav_eval(stale, AS_OF).b1_recency


# ---------------------------- location -----------------------------------

def test_location_hub_is_top() -> None:
    assert location_score(_cand(location="Pune, India")) == 1.0
    assert location_score(_cand(location="Noida, India")) == 1.0


def test_location_metro() -> None:
    assert location_score(_cand(location="Bangalore, India")) == 0.85


def test_location_other_india_relocate_vs_not() -> None:
    reloc = _cand(location="Jaipur, India", willing_to_relocate=True)
    no_reloc = _cand(location="Jaipur, India", willing_to_relocate=False)
    assert loc_eval(reloc).score == 0.7
    assert loc_eval(no_reloc).score == 0.4


def test_location_abroad_is_low() -> None:
    assert location_score(_cand(location="London, UK")) == 0.15


# ---------------------------- education ----------------------------------

def test_education_best_tier_wins() -> None:
    c = _cand(education=[{"tier": "tier_3"}, {"tier": "tier_1"}])
    assert education_tier(c) == 1.0


def test_education_missing_defaults_half() -> None:
    assert education_tier(_cand()) == 0.5
