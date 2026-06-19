"""skills_depth_weighted — rewards genuine, endorsed, long-held skills in the
JD-relevant banks and penalizes off-target (CV/speech/robotics) skills.

For each candidate skill that matches a bank entry:
    trust        = min(1, endorsements/10) * min(1, duration_months/24)
    prof_w       = proficiency weight (expert .. beginner)
    contribution = prof_w * trust * category_weight

The trust term is the anti-stuffing lever: a freshly-added "expert" skill with
no endorsements contributes ~0. Contributions are summed (negatives included),
divided by a normalizer, and clipped to [0, 1].
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .config import load_yaml
from .io import Candidate, Skill

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _norm(name: str) -> str:
    """Lowercase and collapse non-alphanumerics to single spaces for matching."""
    return _NON_ALNUM.sub(" ", name.lower()).strip()


@lru_cache(maxsize=1)
def _bank() -> dict[str, object]:
    cfg = load_yaml("skills_bank.yaml")
    prof_weights = {k.lower(): float(v) for k, v in cfg["proficiency_weights"].items()}
    # name(normalized) -> category weight
    name_to_weight: dict[str, float] = {}
    for category in ("core", "supporting", "bonus", "negative"):
        weight = float(cfg[category]["weight"])
        for skill in cfg[category]["skills"]:
            name_to_weight[_norm(skill)] = weight
    trust = cfg["trust"]
    return {
        "prof_weights": prof_weights,
        "name_to_weight": name_to_weight,
        "endorse_full": float(trust["endorsements_full_at"]),
        "duration_full": float(trust["duration_full_at_months"]),
        "divide_by": float(cfg["normalization"]["divide_by"]),
    }


@dataclass(frozen=True)
class SkillScore:
    score: float
    matched: tuple[str, ...]          # normalized names that matched a bank
    negative_hits: tuple[str, ...]    # off-target skills that subtracted


def _trust(skill: Skill, endorse_full: float, duration_full: float) -> float:
    e = min(1.0, skill.endorsements / endorse_full) if endorse_full > 0 else 0.0
    d = min(1.0, skill.duration_months / duration_full) if duration_full > 0 else 0.0
    return e * d


def evaluate(candidate: Candidate) -> SkillScore:
    bank = _bank()
    prof_weights: dict[str, float] = bank["prof_weights"]  # type: ignore[assignment]
    name_to_weight: dict[str, float] = bank["name_to_weight"]  # type: ignore[assignment]
    endorse_full: float = bank["endorse_full"]  # type: ignore[assignment]
    duration_full: float = bank["duration_full"]  # type: ignore[assignment]
    divide_by: float = bank["divide_by"]  # type: ignore[assignment]

    total = 0.0
    matched: list[str] = []
    negatives: list[str] = []

    for skill in candidate.skills:
        norm = _norm(skill.name)
        cat_weight = name_to_weight.get(norm)
        if cat_weight is None:
            continue
        prof_w = prof_weights.get(skill.proficiency, prof_weights.get("intermediate", 0.4))
        trust = _trust(skill, endorse_full, duration_full)
        contribution = prof_w * trust * cat_weight
        total += contribution
        if cat_weight < 0:
            negatives.append(norm)
        else:
            matched.append(norm)

    normalized = total / divide_by if divide_by else total
    clipped = max(0.0, min(1.0, normalized))
    return SkillScore(clipped, tuple(matched), tuple(negatives))


def skills_depth_weighted(candidate: Candidate) -> float:
    return evaluate(candidate).score


def ranked_contributions(candidate: Candidate) -> list[tuple[Skill, float]]:
    """Return the candidate's bank-matched skills with their (non-negative)
    contribution, sorted by contribution descending then name ascending.
    Used by the reasoning generator to cite a candidate's strongest skills."""
    bank = _bank()
    prof_weights: dict[str, float] = bank["prof_weights"]  # type: ignore[assignment]
    name_to_weight: dict[str, float] = bank["name_to_weight"]  # type: ignore[assignment]
    endorse_full: float = bank["endorse_full"]  # type: ignore[assignment]
    duration_full: float = bank["duration_full"]  # type: ignore[assignment]

    out: list[tuple[Skill, float]] = []
    for skill in candidate.skills:
        cat_weight = name_to_weight.get(_norm(skill.name))
        if cat_weight is None or cat_weight <= 0:
            continue
        prof_w = prof_weights.get(skill.proficiency, prof_weights.get("intermediate", 0.4))
        contribution = prof_w * _trust(skill, endorse_full, duration_full) * cat_weight
        out.append((skill, contribution))
    out.sort(key=lambda pair: (-pair[1], pair[0].name.lower()))
    return out
