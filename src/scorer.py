"""Stage-4 component-score shell: combines the rule-based features with the
cross-encoder signal and the honeypot multiplier into the final score.

    base = 0.20*title_fit + 0.20*skills_depth_weighted + 0.15*career_trajectory
         + 0.20*behavioral_composite + 0.10*experience_years + 0.10*location
         + 0.05*education_tier

    final = base
          * honeypot_multiplier            # 1.0 / 0.85 / 0.3 / 0.0
          * (0.4 + 0.6 * cross_enc_norm)   # cross-encoder dominates the shell
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from . import behavioral, career, education, honeypot, location, skills, title
from .io import Candidate

# Final base weights (sum to 1.0).
WEIGHTS: dict[str, float] = {
    "title_fit": 0.20,
    "skills": 0.20,
    "career": 0.15,
    "behavioral": 0.20,
    "experience": 0.10,
    "location": 0.10,
    "education": 0.05,
}

# Cross-encoder shell factor: final scales by (CE_FLOOR + CE_SPAN * cross_enc_norm).
CE_FLOOR = 0.4
CE_SPAN = 0.6
NEUTRAL_CROSS_ENC = 0.5  # used when the cross-encoder is unavailable

# Decimal places the score is rounded to in the submission CSV. We sort on this
# SAME rounded value so the validator's tie-break rule (equal printed scores ->
# candidate_id ascending) can never be violated by sub-precision ordering.
SCORE_DECIMALS = 6


def experience_years_score(years: float) -> float:
    """Tightest-band-first mapping of years of experience to [0.3, 1.0]."""
    if 5 <= years <= 9:
        return 1.0
    if 4 <= years <= 10:
        return 0.85
    if 3 <= years <= 12:
        return 0.6
    return 0.3


@dataclass(frozen=True)
class ScoreBreakdown:
    """Full per-candidate scoring breakdown (drives ranking and reasoning)."""

    candidate_id: str
    title_fit: float
    title_tier: str
    skills: float
    career: float
    behavioral: float
    experience: float
    location: float
    location_bucket: str
    education: float
    base: float
    honeypot_flags: tuple[str, ...]
    honeypot_multiplier: float
    cross_enc_norm: float
    final: float


def compute_base(candidate: Candidate, as_of: date) -> dict[str, float]:
    """Compute all rule-based sub-scores and the weighted base."""
    title_res = title.classify(candidate)
    loc_res = location.evaluate(candidate)
    sub = {
        "title_fit": title_res.fit,
        "skills": skills.skills_depth_weighted(candidate),
        "career": career.career_trajectory(candidate),
        "behavioral": behavioral.behavioral_composite(candidate, as_of),
        "experience": experience_years_score(candidate.years_of_experience),
        "location": loc_res.score,
        "education": education.education_tier(candidate),
    }
    base = sum(WEIGHTS[k] * v for k, v in sub.items())
    sub["_base"] = base
    sub["_title_tier"] = title_res.tier  # type: ignore[assignment]
    sub["_location_bucket"] = loc_res.bucket  # type: ignore[assignment]
    return sub


def score_candidate(
    candidate: Candidate,
    as_of: date,
    cross_enc_norm: float = NEUTRAL_CROSS_ENC,
) -> ScoreBreakdown:
    """Produce the full :class:`ScoreBreakdown` for one candidate."""
    sub = compute_base(candidate, as_of)
    hp = honeypot.evaluate(candidate)
    ce_factor = CE_FLOOR + CE_SPAN * max(0.0, min(1.0, cross_enc_norm))
    final = sub["_base"] * hp.multiplier * ce_factor

    return ScoreBreakdown(
        candidate_id=candidate.candidate_id,
        title_fit=sub["title_fit"],
        title_tier=str(sub["_title_tier"]),
        skills=sub["skills"],
        career=sub["career"],
        behavioral=sub["behavioral"],
        experience=sub["experience"],
        location=sub["location"],
        location_bucket=str(sub["_location_bucket"]),
        education=sub["education"],
        base=sub["_base"],
        honeypot_flags=hp.triggered,
        honeypot_multiplier=hp.multiplier,
        cross_enc_norm=cross_enc_norm,
        final=final,
    )


def rounded_score(breakdown: ScoreBreakdown) -> float:
    """The score exactly as written to the CSV (rounded to SCORE_DECIMALS)."""
    return round(breakdown.final, SCORE_DECIMALS)


def sort_key(breakdown: ScoreBreakdown) -> tuple[float, str]:
    """Ranking key: ROUNDED score descending, then candidate_id ascending.

    Sorting on the rounded score (not the raw float) guarantees that any two
    rows with the same printed score are ordered by candidate_id ascending,
    matching the validator's tie-break requirement exactly."""
    return (-rounded_score(breakdown), breakdown.candidate_id)
