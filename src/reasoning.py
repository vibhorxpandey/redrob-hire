"""Template-driven reasoning generation (NO LLM at rank-time).

Every fact cited is read directly from the candidate dict — the generator never
invents a skill, company, or role the candidate does not have. Reasoning style
varies by rank band:

    rank  1-10 : lead with strengths (title, tenure, strongest skill, ML prior)
    rank 11-50 : strong on two named skills + concrete career evidence
    rank 51-100: "adjacent fit" framing — strongest signal but main gap

Concerns (long notice, low recruiter response, abroad, services-only,
integrity flags) are surfaced honestly.
"""

from __future__ import annotations

import re

from .io import Candidate
from .scorer import ScoreBreakdown
from .skills import ranked_contributions

_ML_ROLE = re.compile(
    r"\b(ml|machine[ -]?learning|ai|nlp|search|recommendation|"
    r"applied\s+scientist|research\s+engineer|data\s+scientist)\b",
    re.IGNORECASE,
)
_ML_DESC = re.compile(
    r"\b(ranking|retrieval|embeddings?|recommendation|learning[ -]to[ -]rank|"
    r"rag|vector\s+search|relevance|semantic\s+search|a/?b\s*test)\b",
    re.IGNORECASE,
)


def _current_title(c: Candidate) -> str:
    return c.effective_title or "Candidate"


def _years(c: Candidate) -> str:
    y = c.years_of_experience
    return str(int(y)) if y == int(y) else f"{y:.1f}"


def _current_company(c: Candidate) -> str:
    if c.current_company:
        return c.current_company
    role = c.current_role
    return role.company if role and role.company else ""


def _ml_prior(c: Candidate) -> tuple[str, str] | None:
    """First *past* (non-current) role whose title reads as ML/AI/IR work."""
    current = c.current_role
    for entry in c.career_history:
        if entry is current:
            continue
        if entry.title and _ML_ROLE.search(entry.title):
            return entry.title, entry.company
    return None


def _career_evidence(c: Candidate) -> str:
    """A short phrase pulled from a career description that shows IR/ML work."""
    for entry in c.career_history:
        if entry.description and _ML_DESC.search(entry.description):
            match = _ML_DESC.search(entry.description)
            assert match is not None
            term = match.group(0).lower()
            company = f" at {entry.company}" if entry.company else ""
            return f"{term} work{company}"
    return ""


def _skill_phrase(c: Candidate, top_n: int = 1) -> list[str]:
    """Human phrases for the candidate's strongest bank-matched skills."""
    phrases: list[str] = []
    for skill, _ in ranked_contributions(c)[:top_n]:
        phrases.append(
            f"{skill.name} ({skill.proficiency}, {skill.duration_months}mo, "
            f"{skill.endorsements} endorsements)"
        )
    return phrases


def _concerns(c: Candidate, b: ScoreBreakdown) -> list[str]:
    out: list[str] = []
    if b.honeypot_flags:
        out.append(f"{len(b.honeypot_flags)} integrity flag(s)")
    if c.notice_period_days > 90:
        out.append(f"long notice ({c.notice_period_days}d)")
    if c.recruiter_response_rate < 0.3:
        out.append("low recruiter response")
    if b.location_bucket == "outside_india":
        out.append("based abroad, relocation needed")
    if b.location_bucket == "india_no_relocate":
        out.append("not open to relocate")
    return out


def _main_gap(c: Candidate, b: ScoreBreakdown) -> str:
    """The single biggest weakness, for the band-3 'but ...' clause."""
    if b.title_tier in {"C", "D"}:
        return "title is off the core IR/ML track"
    if b.skills < 0.2:
        return "thin verified IR/search skill depth"
    if b.career < 0.5:
        return "limited ML career evidence"
    concerns = _concerns(c, b)
    return concerns[0] if concerns else "narrower JD overlap than higher ranks"


def _clean(text: str) -> str:
    """Collapse whitespace/newlines so the reasoning stays single-line for CSV."""
    return re.sub(r"\s+", " ", text).strip()


def generate(candidate: Candidate, breakdown: ScoreBreakdown, rank: int) -> str:
    """Return a single-line, fact-grounded reasoning string for the given rank."""
    title = _current_title(candidate)
    company = _current_company(candidate)
    at_company = f" at {company}" if company else ""
    skills = _skill_phrase(candidate, top_n=2)
    concerns = _concerns(candidate, breakdown)
    concern_clause = f"; {', '.join(concerns)}" if concerns else ""

    if rank <= 10:
        prior = _ml_prior(candidate)
        prior_clause = f"; prior {prior[0]} at {prior[1]}" if prior else ""
        skill_clause = f"; strongest skill {skills[0]}" if skills else ""
        text = (
            f"{title} with {_years(candidate)}y{at_company}"
            f"{skill_clause}{prior_clause}{concern_clause}."
        )
    elif rank <= 50:
        if len(skills) >= 2:
            skill_clause = f"strong on {skills[0]} and {skills[1]}"
        elif skills:
            skill_clause = f"strong on {skills[0]}"
        else:
            skill_clause = "general engineering background"
        evidence = _career_evidence(candidate)
        evidence_clause = f"; {evidence}" if evidence else ""
        text = f"{title}; {skill_clause}{evidence_clause}{concern_clause}."
    else:
        signal = skills[0] if skills else (_career_evidence(candidate) or f"{title} background")
        gap = _main_gap(candidate, breakdown)
        text = f"Adjacent fit: {title} with {_years(candidate)}y; strongest signal {signal} but {gap}."

    return _clean(text)
