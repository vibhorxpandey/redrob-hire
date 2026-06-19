"""Candidate schema (pydantic v2) and streaming JSONL loader.

The models mirror ``bundle/candidate_schema.json`` (the real records nest fields
under ``profile`` and ``redrob_signals``; see :meth:`Candidate._flatten_nested`).
They are deliberately lenient (``extra="allow"``, wide defaults) so that
unexpected or missing fields in the dataset never crash the streaming loader.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from dateutil import parser as date_parser
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# Mapping of redrob_signals.* keys lifted to the flat Candidate model.
_SIGNAL_FIELDS = (
    "last_active_date",
    "recruiter_response_rate",
    "profile_completeness_score",
    "open_to_work_flag",
    "willing_to_relocate",
    "notice_period_days",
    "github_activity_score",
    "interview_completion_rate",
    "applications_submitted_30d",
    "profile_views_received_30d",
)
# Mapping of profile.* keys lifted to the flat Candidate model.
_PROFILE_FIELDS = (
    "headline",
    "summary",
    "location",
    "country",
    "years_of_experience",
    "current_title",
    "current_company",
)


def _coerce_date(value: Any) -> Optional[date]:
    """Best-effort parse of a date-like value into a ``date``; ``None`` on failure."""
    if value is None or value == "":
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    try:
        return date_parser.parse(str(value)).date()
    except (ValueError, OverflowError, TypeError):
        return None


class Skill(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = ""
    proficiency: str = "intermediate"
    endorsements: int = 0
    duration_months: int = 0

    @field_validator("proficiency", mode="before")
    @classmethod
    def _norm_prof(cls, v: Any) -> str:
        return str(v).strip().lower() if v is not None else "intermediate"

    @field_validator("endorsements", "duration_months", mode="before")
    @classmethod
    def _int_or_zero(cls, v: Any) -> int:
        try:
            return max(0, int(round(float(v))))
        except (ValueError, TypeError):
            return 0


class CareerEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    title: str = ""
    company: str = ""
    description: str = ""
    duration_months: int = 0
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: bool = False

    @field_validator("description", mode="before")
    @classmethod
    def _join_desc(cls, v: Any) -> str:
        # Descriptions may arrive as a list of bullet strings.
        if isinstance(v, (list, tuple)):
            return " ".join(str(x) for x in v if x)
        return "" if v is None else str(v)

    @field_validator("duration_months", mode="before")
    @classmethod
    def _int_or_zero(cls, v: Any) -> int:
        try:
            return max(0, int(round(float(v))))
        except (ValueError, TypeError):
            return 0

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def _date(cls, v: Any) -> Optional[date]:
        return _coerce_date(v)


class Education(BaseModel):
    model_config = ConfigDict(extra="allow")

    institution: str = ""
    degree: str = ""
    tier: str = "unknown"
    start_year: Optional[int] = None
    end_year: Optional[int] = None

    @field_validator("tier", mode="before")
    @classmethod
    def _norm_tier(cls, v: Any) -> str:
        return str(v).strip().lower().replace(" ", "_") if v else "unknown"

    @field_validator("start_year", "end_year", mode="before")
    @classmethod
    def _year(cls, v: Any) -> Optional[int]:
        try:
            return int(v)
        except (ValueError, TypeError):
            return None


class Candidate(BaseModel):
    """A single candidate record. Lenient by design (see module docstring)."""

    model_config = ConfigDict(extra="allow")

    candidate_id: str
    headline: str = ""
    summary: str = ""
    location: str = ""
    country: str = ""
    years_of_experience: float = 0.0
    current_title: str = ""
    current_company: str = ""

    last_active_date: Optional[date] = None
    recruiter_response_rate: float = 0.0
    profile_completeness_score: float = 0.0
    open_to_work_flag: bool = False
    willing_to_relocate: bool = False
    notice_period_days: int = 90
    github_activity_score: float = -1.0
    interview_completion_rate: float = 0.0
    applications_submitted_30d: int = 0
    profile_views_received_30d: int = 0

    career_history: list[CareerEntry] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _flatten_nested(cls, data: Any) -> Any:
        """Lift the real dataset's nested ``profile`` / ``redrob_signals`` blocks
        into flat top-level fields. Already-flat inputs (tests, fixtures) pass
        through untouched."""
        if not isinstance(data, dict):
            return data
        profile = data.get("profile")
        signals = data.get("redrob_signals")
        if not isinstance(profile, dict) and not isinstance(signals, dict):
            return data
        flat = dict(data)
        if isinstance(profile, dict):
            for key in _PROFILE_FIELDS:
                if key in profile and key not in flat:
                    flat[key] = profile[key]
        if isinstance(signals, dict):
            for key in _SIGNAL_FIELDS:
                if key in signals and key not in flat:
                    flat[key] = signals[key]
        return flat

    @field_validator("candidate_id", mode="before")
    @classmethod
    def _str_id(cls, v: Any) -> str:
        if v is None:
            raise ValueError("candidate_id is required")
        return str(v)

    @field_validator(
        "headline", "summary", "location", "country", "current_title", "current_company",
        mode="before",
    )
    @classmethod
    def _str_field(cls, v: Any) -> str:
        return "" if v is None else str(v)

    @field_validator("last_active_date", mode="before")
    @classmethod
    def _active_date(cls, v: Any) -> Optional[date]:
        return _coerce_date(v)

    @field_validator("years_of_experience", mode="before")
    @classmethod
    def _yoe(cls, v: Any) -> float:
        try:
            return max(0.0, float(v))
        except (ValueError, TypeError):
            return 0.0

    def synthesized_text(self, max_chars: int = 1600) -> str:
        """Concatenate headline + summary + top-3 career descriptions for the
        cross-encoder. ~400 tokens ≈ 1600 chars; truncate hard."""
        parts: list[str] = []
        if self.headline:
            parts.append(self.headline)
        if self.summary:
            parts.append(self.summary)
        for entry in self.career_history[:3]:
            seg = " ".join(p for p in (entry.title, entry.company, entry.description) if p)
            if seg:
                parts.append(seg)
        text = " | ".join(parts)
        return text[:max_chars]

    def embedding_text(self, max_chars: int = 512) -> str:
        """Shorter text for the bi-encoder (Stage-2 filter only). Kept compact
        (~100-130 tokens) because dense retrieval just pre-filters to 500 — the
        cross-encoder does the precise scoring on the full synthesized text.
        Front-loads the most discriminative fields."""
        role = self.current_role
        parts = [self.headline, self.effective_title, self.summary]
        if role and role.description:
            parts.append(role.description)
        text = " | ".join(p for p in parts if p)
        return text[:max_chars]

    def lexical_text(self) -> str:
        """Text for BM25: headline + summary + all career descriptions."""
        parts: list[str] = [self.headline, self.summary, self.current_title]
        for entry in self.career_history:
            parts.extend([entry.title, entry.description])
        return " ".join(p for p in parts if p)

    @property
    def current_role(self) -> Optional[CareerEntry]:
        """The current career entry: the ``is_current`` one, else the latest by
        start_date, else the first listed (None if there is no history)."""
        if not self.career_history:
            return None
        for entry in self.career_history:
            if entry.is_current:
                return entry
        dated = [e for e in self.career_history if e.start_date is not None]
        if dated:
            return max(dated, key=lambda e: e.start_date)  # type: ignore[arg-type]
        return self.career_history[0]

    @property
    def effective_title(self) -> str:
        """Authoritative current title: profile.current_title, else current
        role title, else headline."""
        if self.current_title:
            return self.current_title
        role = self.current_role
        if role and role.title:
            return role.title
        return self.headline


def iter_candidates(path: str | Path) -> Iterator[Candidate]:
    """Stream-parse a JSONL file, yielding validated :class:`Candidate` objects.

    Malformed lines are logged and skipped (never silently swallowed).

    Args:
        path: Path to a ``.jsonl`` file (one JSON object per line).

    Yields:
        Validated Candidate instances, in file order.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Candidates file not found: {path}")

    skipped = 0
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                skipped += 1
                logger.warning("Skipping malformed JSON at line %d: %s", lineno, exc)
                continue
            try:
                yield Candidate.model_validate(raw)
            except Exception as exc:  # noqa: BLE001 — log + skip, never crash the stream
                skipped += 1
                logger.warning("Skipping invalid candidate at line %d: %s", lineno, exc)
                continue
    if skipped:
        logger.info("iter_candidates: skipped %d malformed/invalid lines", skipped)


def iter_json_array(path: str | Path) -> Iterator[Candidate]:
    """Parse a ``.json`` file containing a top-level JSON array of candidate
    objects (the small ``sample_candidates.json`` format). Invalid records are
    logged and skipped."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Candidates file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        records = json.load(fh)
    if not isinstance(records, list):
        raise ValueError(f"{path} is not a JSON array")
    skipped = 0
    for idx, raw in enumerate(records):
        try:
            yield Candidate.model_validate(raw)
        except Exception as exc:  # noqa: BLE001 — log + skip
            skipped += 1
            logger.warning("Skipping invalid candidate at index %d: %s", idx, exc)
    if skipped:
        logger.info("iter_json_array: skipped %d invalid records", skipped)


def _is_json_array(path: Path) -> bool:
    """Sniff whether a file's first non-whitespace byte begins a JSON array."""
    with path.open("r", encoding="utf-8") as fh:
        while True:
            ch = fh.read(1)
            if ch == "":
                return False
            if not ch.isspace():
                return ch == "["


def iter_any(path: str | Path) -> Iterator[Candidate]:
    """Dispatch to JSONL or JSON-array parsing based on file content."""
    path = Path(path)
    if _is_json_array(path):
        yield from iter_json_array(path)
    else:
        yield from iter_candidates(path)


def load_candidates(path: str | Path) -> list[Candidate]:
    """Eagerly load all candidates into a list (handles both JSONL and the
    JSON-array sample format). Use for small samples; stream the 100K file
    with :func:`iter_candidates` instead."""
    return list(iter_any(path))
