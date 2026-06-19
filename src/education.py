"""education_tier — maps the best (highest) education tier on the profile to a
score. tier_1 -> 1.0, tier_2 -> 0.85, tier_3 -> 0.7, tier_4/unknown -> 0.5.
"""

from __future__ import annotations

from .io import Candidate

_TIER_SCORES: dict[str, float] = {
    "tier_1": 1.0,
    "tier_2": 0.85,
    "tier_3": 0.7,
    "tier_4": 0.5,
    "unknown": 0.5,
}
_DEFAULT = 0.5


def education_tier(candidate: Candidate) -> float:
    """Return the score of the candidate's best education tier."""
    if not candidate.education:
        return _DEFAULT
    return max(_TIER_SCORES.get(edu.tier, _DEFAULT) for edu in candidate.education)
