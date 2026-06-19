"""career_trajectory — rewards an ML/IR career arc, penalizes pure-services
careers and non-IC manager/architect titles without recent coding evidence.

    base 0.5
      +0.3  any past role title is ML/AI/NLP/Search/Recommendation/DS/etc.
      +0.2  descriptions mention ranking/retrieval/embeddings/RAG/etc.
      -0.4  ENTIRE career at mass-staffing consulting firms
      -0.2  current title Manager/Architect/Tech Lead w/o IC coding evidence
            in the last 18 months
    clip [0, 1]
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .config import load_yaml
from .io import Candidate

_ROLE_TERMS = re.compile(
    r"\b(ml|machine[ -]?learning|ai|nlp|search|recommendation|"
    r"applied\s+scientist|research\s+engineer|data\s+scientist)\b",
    re.IGNORECASE,
)
_DESC_TERMS = re.compile(
    r"\b(ranking|retrieval|embeddings?|recommendation|a/?b\s*test|"
    r"production\s+ml|learning[ -]to[ -]rank|rag|vector\s+search|relevance)\b",
    re.IGNORECASE,
)
_NON_IC_TITLE = re.compile(r"\b(manager|architect|tech\s+lead)\b", re.IGNORECASE)
_IC_EVIDENCE = re.compile(
    r"\b(coded|built|implemented|developed|python|pytorch|tensorflow|"
    r"shipped|prototyped|engineered|wrote)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CareerScore:
    score: float
    consulting_only: bool
    has_ml_role: bool
    has_ml_descriptions: bool
    non_ic_penalty: bool


@lru_cache(maxsize=1)
def _consulting_firms() -> tuple[str, ...]:
    cfg = load_yaml("consulting_firms.yaml")
    return tuple(f.lower() for f in cfg["consulting_firms"])


def _is_consulting_only(candidate: Candidate) -> bool:
    firms = _consulting_firms()
    companies = [e.company.lower() for e in candidate.career_history if e.company]
    if not companies:
        return False
    return all(any(firm in company for firm in firms) for company in companies)


def _recent_ic_evidence(candidate: Candidate) -> bool:
    """IC coding evidence in the current role's description."""
    current = candidate.current_role
    if current is None:
        return False
    return bool(_IC_EVIDENCE.search(current.description))


def evaluate(candidate: Candidate) -> CareerScore:
    score = 0.5

    has_ml_role = any(_ROLE_TERMS.search(e.title) for e in candidate.career_history)
    if has_ml_role:
        score += 0.3

    has_ml_desc = any(_DESC_TERMS.search(e.description) for e in candidate.career_history)
    if has_ml_desc:
        score += 0.2

    consulting_only = _is_consulting_only(candidate)
    if consulting_only:
        score -= 0.4

    non_ic_penalty = False
    current_title = candidate.effective_title or candidate.headline
    if _NON_IC_TITLE.search(current_title) and not _recent_ic_evidence(candidate):
        score -= 0.2
        non_ic_penalty = True

    score = max(0.0, min(1.0, score))
    return CareerScore(score, consulting_only, has_ml_role, has_ml_desc, non_ic_penalty)


def career_trajectory(candidate: Candidate) -> float:
    return evaluate(candidate).score
