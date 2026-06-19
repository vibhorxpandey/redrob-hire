"""Honeypot detection — cheap, deterministic structural rules that catch
fabricated / inconsistent profiles. Each rule is independent; the count of
tripped rules maps to a stepwise multiplier applied in the final score.

Design target: catch ~80% of planted honeypots while keeping <5% of them in
the top 100.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .io import Candidate

_STRONG_PROFICIENCY = {"expert", "advanced"}


@dataclass(frozen=True)
class HoneypotResult:
    """Outcome of honeypot evaluation for a single candidate."""

    triggered: tuple[str, ...] = field(default_factory=tuple)

    @property
    def n_flags(self) -> int:
        return len(self.triggered)

    @property
    def multiplier(self) -> float:
        return honeypot_multiplier(self.n_flags)


def honeypot_multiplier(n_flags: int) -> float:
    """Stepwise multiplier: 0 flags -> 1.0, 1 -> 0.85, 2-3 -> 0.3, 4+ -> 0.0."""
    if n_flags <= 0:
        return 1.0
    if n_flags == 1:
        return 0.85
    if n_flags <= 3:
        return 0.3
    return 0.0


def evaluate(candidate: Candidate) -> HoneypotResult:
    """Apply all honeypot rules and return which fired.

    Rules (see project spec):
      1. total career months exceed plausible tenure for stated experience
      2. >=4 strong-proficiency skills each held <=3 months
      3. >=10 skills with median endorsements < 3
      4. claims experience but no career entry has real duration
      5. an education span longer than 8 years
      6. high recruiter response but zero applications and zero profile views
    """
    triggered: list[str] = []

    total_months = sum(max(0, e.duration_months) for e in candidate.career_history)
    yoe = candidate.years_of_experience

    # Rule 1 — inflated tenure vs. stated experience.
    if total_months > 12 * yoe + 12:
        triggered.append("rule1_tenure_exceeds_experience")

    # Rule 2 — many strong skills with implausibly short duration.
    short_strong = sum(
        1
        for s in candidate.skills
        if s.proficiency in _STRONG_PROFICIENCY and s.duration_months <= 3
    )
    if short_strong >= 4:
        triggered.append("rule2_strong_skills_too_short")

    # Rule 3 — skill spam with thin endorsements.
    if len(candidate.skills) >= 10:
        median_endorse = statistics.median(s.endorsements for s in candidate.skills)
        if median_endorse < 3:
            triggered.append("rule3_skill_spam_low_endorsements")

    # Rule 4 — experience claimed but no real tenure recorded.
    if yoe > 0 and not any(e.duration_months > 0 for e in candidate.career_history):
        triggered.append("rule4_no_real_tenure")

    # Rule 5 — impossible education span.
    for edu in candidate.education:
        if (
            edu.start_year is not None
            and edu.end_year is not None
            and edu.end_year > edu.start_year + 8
        ):
            triggered.append("rule5_education_span_too_long")
            break

    # Rule 6 — high response rate with no inbound/outbound activity.
    if (
        candidate.recruiter_response_rate > 0.9
        and candidate.applications_submitted_30d == 0
        and candidate.profile_views_received_30d == 0
    ):
        triggered.append("rule6_response_without_activity")

    return HoneypotResult(triggered=tuple(triggered))
