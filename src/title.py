"""4-tier title classifier (Stage 1 gate + ``title_fit`` component).

Resolution order:
  1. Tier A pattern        -> A (1.0)
  2. Tier D pattern        -> D (0.0), UNLESS it is a Java/.NET developer
                              whose career shows an ML pivot (rescued to B)
  3. Tier B pattern        -> B (0.55) iff ML evidence present, else C (0.30)
  4. Tier C pattern        -> C (0.30)
  5. unmatched             -> 0.30 with ML evidence, else 0.15

The patterns and ML-evidence terms live in ``data/title_classifier.yaml``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .config import load_yaml
from .io import Candidate

# Java/.NET developers are Tier D by default but rescued to Tier B when their
# career history shows an ML pivot (per spec).
_RESCUABLE_D = re.compile(r"\b(\.?net|java)\s+developer\b", re.IGNORECASE)


@dataclass(frozen=True)
class TitleResult:
    tier: str
    fit: float
    ml_evidence: bool
    matched: str  # human-readable note on what matched


@lru_cache(maxsize=1)
def _compiled() -> dict[str, object]:
    cfg = load_yaml("title_classifier.yaml")
    tiers = cfg["tiers"]
    compiled = {
        letter: {
            "fit": float(spec["fit"]),
            "requires_ml_evidence": bool(spec.get("requires_ml_evidence", False)),
            "patterns": [re.compile(p, re.IGNORECASE) for p in spec["patterns"]],
        }
        for letter, spec in tiers.items()
    }
    evidence_terms = [t.lower() for t in cfg["ml_evidence_terms"]]
    return {"tiers": compiled, "evidence_terms": evidence_terms}


def _title_text(candidate: Candidate) -> str:
    """The string we classify: headline plus the authoritative current title."""
    parts = [candidate.headline, candidate.effective_title]
    return " ".join(p for p in parts if p)


def _evidence_text(candidate: Candidate) -> str:
    parts = [candidate.summary]
    for entry in candidate.career_history:
        parts.extend([entry.title, entry.description])
    return " ".join(p for p in parts if p).lower()


def _has_ml_evidence(candidate: Candidate, terms: list[str]) -> bool:
    text = _evidence_text(candidate)
    return any(term in text for term in terms)


def _matches(patterns: list[re.Pattern[str]], text: str) -> bool:
    return any(p.search(text) for p in patterns)


def classify(candidate: Candidate) -> TitleResult:
    """Classify a candidate into a title tier and return its ``title_fit``."""
    data = _compiled()
    tiers: dict[str, dict] = data["tiers"]  # type: ignore[assignment]
    evidence_terms: list[str] = data["evidence_terms"]  # type: ignore[assignment]

    title_text = _title_text(candidate)
    ml_evidence = _has_ml_evidence(candidate, evidence_terms)

    # 1. Tier A — unambiguous on-target titles win outright.
    if _matches(tiers["A"]["patterns"], title_text):
        return TitleResult("A", tiers["A"]["fit"], ml_evidence, "tier_A_title")

    # 2. Tier D — killer trap, with the Java/.NET ML-pivot rescue.
    if _matches(tiers["D"]["patterns"], title_text):
        if _RESCUABLE_D.search(title_text) and ml_evidence:
            return TitleResult("B", tiers["B"]["fit"], ml_evidence, "java_dotnet_ml_pivot")
        return TitleResult("D", tiers["D"]["fit"], ml_evidence, "tier_D_title")

    # 3. Tier B — needs explicit ML evidence, else demote to C.
    if _matches(tiers["B"]["patterns"], title_text):
        if ml_evidence:
            return TitleResult("B", tiers["B"]["fit"], ml_evidence, "tier_B_with_ml_evidence")
        return TitleResult("C", tiers["C"]["fit"], ml_evidence, "tier_B_title_no_evidence")

    # 4. Tier C.
    if _matches(tiers["C"]["patterns"], title_text):
        return TitleResult("C", tiers["C"]["fit"], ml_evidence, "tier_C_title")

    # 5. Unmatched title — lean on ML evidence.
    if ml_evidence:
        return TitleResult("C", 0.30, ml_evidence, "unmatched_with_ml_evidence")
    return TitleResult("D", 0.15, ml_evidence, "unmatched_no_evidence")


def title_fit(candidate: Candidate) -> float:
    """Convenience accessor returning just the numeric title fit in [0, 1]."""
    return classify(candidate).fit
