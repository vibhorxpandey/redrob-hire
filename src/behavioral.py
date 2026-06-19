"""behavioral_composite — geometric mean of seven behavioral sub-signals
(the JD explicitly asks for a geometric combination so that a candidate must
be reasonable on *every* axis, not just on average).

    b1 recency        = exp(-days_since_active / 120)
    b2 response       = recruiter_response_rate
    b3 completeness   = profile_completeness_score / 100
    b4 open_to_work   = 1.0 if open else 0.6
    b5 notice_period  = piecewise on notice_period_days
    b6 github         = 0.5 if score == -1 (unknown) else score / 100
    b7 interviews     = interview_completion_rate (0.5 if reported as 0)
    composite         = (b1*b2*...*b7) ** (1/7)

Each factor is floored at EPS so a single missing/zero signal dampens but does
not annihilate the composite (a pragmatic deviation from a pure geometric mean
where any zero would zero the whole score).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from .io import Candidate

EPS = 0.05
_RECENCY_TAU_DAYS = 120.0
_UNKNOWN_DAYS = 365  # used when last_active_date is missing


@dataclass(frozen=True)
class BehavioralScore:
    composite: float
    b1_recency: float
    b2_response: float
    b3_completeness: float
    b4_open_to_work: float
    b5_notice: float
    b6_github: float
    b7_interview: float
    days_since_active: int


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _notice_factor(days: int) -> float:
    if days <= 30:
        return 1.0
    if days <= 60:
        return 0.85
    if days <= 90:
        return 0.7
    if days <= 180:
        return 0.55
    return 0.4


def days_since_active(candidate: Candidate, as_of: date) -> int:
    if candidate.last_active_date is None:
        return _UNKNOWN_DAYS
    delta = (as_of - candidate.last_active_date).days
    return max(0, delta)


def evaluate(candidate: Candidate, as_of: date) -> BehavioralScore:
    dsa = days_since_active(candidate, as_of)
    b1 = math.exp(-dsa / _RECENCY_TAU_DAYS)
    b2 = _clip01(candidate.recruiter_response_rate)
    b3 = _clip01(candidate.profile_completeness_score / 100.0)
    b4 = 1.0 if candidate.open_to_work_flag else 0.6
    b5 = _notice_factor(candidate.notice_period_days)

    if candidate.github_activity_score == -1:
        b6 = 0.5
    else:
        b6 = _clip01(candidate.github_activity_score / 100.0)

    b7 = candidate.interview_completion_rate if candidate.interview_completion_rate > 0 else 0.5
    b7 = _clip01(b7)

    factors = [b1, b2, b3, b4, b5, b6, b7]
    floored = [max(EPS, f) for f in factors]
    log_mean = sum(math.log(f) for f in floored) / len(floored)
    composite = math.exp(log_mean)

    return BehavioralScore(
        composite=_clip01(composite),
        b1_recency=b1,
        b2_response=b2,
        b3_completeness=b3,
        b4_open_to_work=b4,
        b5_notice=b5,
        b6_github=b6,
        b7_interview=b7,
        days_since_active=dsa,
    )


def behavioral_composite(candidate: Candidate, as_of: date) -> float:
    return evaluate(candidate, as_of).composite
