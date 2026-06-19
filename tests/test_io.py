"""Tests for src.io — the nested→flat flattening, current-role resolution, and
both loader formats (JSON array sample + JSONL stream)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from src.io import Candidate, iter_any, load_candidates

REAL_SAMPLE = Path("bundle/sample_candidates.json")

# A record in the REAL nested shape (profile.* / redrob_signals.*).
NESTED = {
    "candidate_id": "CAND_0000001",
    "profile": {
        "headline": "Backend Engineer | SQL, Spark",
        "summary": "Builds data services.",
        "location": "Pune",
        "country": "India",
        "years_of_experience": 6.5,
        "current_title": "Senior Backend Engineer",
        "current_company": "Acme",
    },
    "career_history": [
        {"title": "Backend Engineer", "company": "Old Co", "duration_months": 24,
         "start_date": "2018-01-01", "is_current": False},
        {"title": "Senior Backend Engineer", "company": "Acme", "duration_months": 30,
         "start_date": "2021-06-01", "is_current": True},
    ],
    "skills": [{"name": "Python", "proficiency": "expert", "endorsements": 20, "duration_months": 40}],
    "education": [{"institution": "IIT", "tier": "tier_1", "start_year": 2014, "end_year": 2018}],
    "redrob_signals": {
        "profile_completeness_score": 88,
        "last_active_date": "2026-06-01",
        "open_to_work_flag": True,
        "willing_to_relocate": False,
        "notice_period_days": 45,
        "github_activity_score": 70,
        "interview_completion_rate": 0.8,
        "applications_submitted_30d": 3,
        "profile_views_received_30d": 25,
        "recruiter_response_rate": 0.6,
    },
}


def test_nested_record_flattens_to_top_level() -> None:
    c = Candidate.model_validate(NESTED)
    assert c.headline.startswith("Backend Engineer")
    assert c.country == "India"
    assert c.years_of_experience == 6.5
    assert c.current_title == "Senior Backend Engineer"
    assert c.notice_period_days == 45
    assert c.recruiter_response_rate == 0.6
    assert c.last_active_date == date(2026, 6, 1)


def test_current_role_prefers_is_current() -> None:
    c = Candidate.model_validate(NESTED)
    assert c.current_role is not None
    assert c.current_role.company == "Acme"
    assert c.effective_title == "Senior Backend Engineer"


def test_flat_record_passes_through_untouched() -> None:
    flat = {"candidate_id": "X", "headline": "ML Engineer", "years_of_experience": 5}
    c = Candidate.model_validate(flat)
    assert c.headline == "ML Engineer"
    assert c.years_of_experience == 5


def test_missing_optional_fields_get_defaults() -> None:
    c = Candidate.model_validate({"candidate_id": "Y"})
    assert c.skills == [] and c.career_history == []
    assert c.github_activity_score == -1.0  # "no github linked" sentinel


def test_real_sample_loads_and_is_nested() -> None:
    cands = load_candidates(REAL_SAMPLE)
    assert len(cands) == 50
    assert all(c.candidate_id.startswith("CAND_") for c in cands)
    # every record should expose a non-empty effective title after flattening
    assert all(c.effective_title for c in cands)


def test_iter_any_dispatches_json_array() -> None:
    cands = list(iter_any(REAL_SAMPLE))
    assert len(cands) == 50
