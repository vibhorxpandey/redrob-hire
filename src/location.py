"""location scoring — favors Redrob hubs, then metros, then relocatable
candidates, then non-relocatable, then abroad.

    Pune / Noida                          -> 1.0
    Delhi NCR / Mumbai / Hyderabad / Blr  -> 0.85
    other India + willing_to_relocate     -> 0.7
    other India - willing_to_relocate     -> 0.4
    outside India                         -> 0.15
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .config import load_yaml
from .io import Candidate


@dataclass(frozen=True)
class LocationScore:
    score: float
    bucket: str


@lru_cache(maxsize=1)
def _cfg() -> dict[str, object]:
    cfg = load_yaml("city_tiers.yaml")
    return {
        "top": ([c.lower() for c in cfg["top_priority"]["cities"]], float(cfg["top_priority"]["score"])),
        "metro": ([c.lower() for c in cfg["tier_metro"]["cities"]], float(cfg["tier_metro"]["score"])),
        "relocate": float(cfg["other_india_relocate"]["score"]),
        "no_relocate": float(cfg["other_india_no_relocate"]["score"]),
        "outside": float(cfg["outside_india"]["score"]),
        "india_markers": [m.lower() for m in cfg["india_markers"]],
    }


def _contains_any(text: str, needles: list[str]) -> bool:
    return any(n in text for n in needles)


def evaluate(candidate: Candidate) -> LocationScore:
    cfg = _cfg()
    loc = candidate.location.lower().strip()

    if not loc:
        # Unknown location: treat as non-relocatable other-India by default.
        return LocationScore(cfg["no_relocate"], "unknown")  # type: ignore[arg-type]

    top_cities, top_score = cfg["top"]  # type: ignore[misc]
    metro_cities, metro_score = cfg["metro"]  # type: ignore[misc]

    if _contains_any(loc, top_cities):
        return LocationScore(top_score, "top_priority")
    if _contains_any(loc, metro_cities):
        return LocationScore(metro_score, "metro")

    country = candidate.country.lower().strip()
    in_india = "india" in country or _contains_any(loc, cfg["india_markers"])  # type: ignore[arg-type]
    if in_india:
        if candidate.willing_to_relocate:
            return LocationScore(cfg["relocate"], "india_relocate")  # type: ignore[arg-type]
        return LocationScore(cfg["no_relocate"], "india_no_relocate")  # type: ignore[arg-type]

    return LocationScore(cfg["outside"], "outside_india")  # type: ignore[arg-type]


def location_score(candidate: Candidate) -> float:
    return evaluate(candidate).score
