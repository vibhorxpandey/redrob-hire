#input_type_name: ScoreCandidateInput
#output_type_name: ScoreCandidateResult
#function_name: score_candidate
# Inlined deterministic JD-fit + honeypot scoring. Self-contained — no external
# imports beyond what the Lemma sandbox already provides (pydantic, stdlib).
#
# Mirrors the full redrob-ranker pipeline architecture:
#   final = base * honeypot_multiplier * (CE_FLOOR + CE_SPAN * cross_enc_norm)
# where `base` is the weighted sum of 7 component scorers, `honeypot_multiplier`
# follows the documented 1.0/0.85/0.3/0.0 ladder, and the cross-encoder runs
# in its neutral degraded mode (0.5) inside the sandbox — exactly as the
# original wrapper does when torch/model-cache is unavailable.
#
# The corpus stages (BM25 + BGE-M3 dense retrieval) are upstream pre-ranking
# operations that don't apply to single-candidate scoring; this is the same
# architectural split documented in src/score.py.
from typing import Any
import statistics
from lemma_sdk import FunctionContext
from pydantic import BaseModel, Field


# === Component weights (sum to 1.0) — identical to src/scorer.py ===
WEIGHTS = {
    "title_fit": 0.20, "skills": 0.20, "career": 0.15,
    "behavioral": 0.20, "experience": 0.10, "location": 0.10, "education": 0.05,
}
CE_FLOOR, CE_SPAN = 0.4, 0.6
NEUTRAL_CROSS_ENC = 0.5
SCORE_DECIMALS = 6
HONEYPOT_REJECT_MIN_FLAGS = 2

_STRONG_PROFICIENCY = {"expert", "advanced"}

_HONEYPOT_REASONS = {
    "rule1_tenure_exceeds_experience": "Total career tenure exceeds what the stated years of experience allow.",
    "rule2_strong_skills_too_short": "Several 'expert/advanced' skills were held for only a few months.",
    "rule3_skill_spam_low_endorsements": "Long skill list with near-zero endorsements (keyword stuffing).",
    "rule4_no_real_tenure": "Claims experience but no role has any recorded duration.",
    "rule5_education_span_too_long": "An education entry spans an implausibly long period (>8 years).",
    "rule6_response_without_activity": "High recruiter-response rate with zero applications and zero profile views.",
}

_TITLE_TIERS = {
    "principal": 1.0, "staff": 0.95, "lead": 0.9, "senior": 0.85,
    "manager": 0.8, "head": 0.85, "director": 0.9,
    "engineer": 0.6, "developer": 0.6, "analyst": 0.55,
    "junior": 0.3, "intern": 0.15, "trainee": 0.15,
}

_EDU_TIER_SCORES = {
    "tier_1": 1.0, "tier1": 1.0, "tier_2": 0.7, "tier2": 0.7,
    "tier_3": 0.5, "tier3": 0.5, "unknown": 0.4, "": 0.4,
}


# === Input / Output models ===
class ScoreCandidateInput(BaseModel):
    # Accepts either a raw resume string OR a structured candidate dict.
    # Structured input enables honeypot rules + full component scoring;
    # free-text degrades to keyword-overlap only (documented degraded mode).
    resume_text: str = ""
    jd_text: str = ""
    candidate: dict = Field(default_factory=dict)


class ScoreCandidateResult(BaseModel):
    candidate_id: str
    score: float
    score_breakdown: dict[str, Any] = Field(default_factory=dict)
    honeypot_flag: bool = False
    honeypot_reason: str = ""
    honeypot_flags: list[str] = Field(default_factory=list)
    honeypot_n_flags: int = 0
    reasoning: str = ""


# === Honeypot rules — verbatim port of src/honeypot.evaluate() ===
def _honeypot_evaluate(c: dict) -> list[str]:
    triggered = []
    career = c.get("career_history", []) or []
    skills = c.get("skills", []) or []
    education = c.get("education", []) or []
    yoe = float(c.get("years_of_experience", 0) or 0)

    total_months = sum(max(0, int(e.get("duration_months", 0) or 0)) for e in career)
    if total_months > 12 * yoe + 12:
        triggered.append("rule1_tenure_exceeds_experience")

    short_strong = sum(
        1 for s in skills
        if str(s.get("proficiency", "")).lower() in _STRONG_PROFICIENCY
        and int(s.get("duration_months", 0) or 0) <= 3
    )
    if short_strong >= 4:
        triggered.append("rule2_strong_skills_too_short")

    if len(skills) >= 10:
        endorsements = [int(s.get("endorsements", 0) or 0) for s in skills]
        if statistics.median(endorsements) < 3:
            triggered.append("rule3_skill_spam_low_endorsements")

    if yoe > 0 and not any(int(e.get("duration_months", 0) or 0) > 0 for e in career):
        triggered.append("rule4_no_real_tenure")

    for edu in education:
        s, e = edu.get("start_year"), edu.get("end_year")
        if s is not None and e is not None:
            try:
                if int(e) > int(s) + 8:
                    triggered.append("rule5_education_span_too_long")
                    break
            except (ValueError, TypeError):
                pass

    if (
        float(c.get("recruiter_response_rate", 0) or 0) > 0.9
        and int(c.get("applications_submitted_30d", 0) or 0) == 0
        and int(c.get("profile_views_received_30d", 0) or 0) == 0
    ):
        triggered.append("rule6_response_without_activity")

    return triggered


def _honeypot_multiplier(n: int) -> float:
    if n <= 0: return 1.0
    if n == 1: return 0.85
    if n <= 3: return 0.3
    return 0.0


# === Component scorers (rule-based, no YAML lookups) ===
def _title_fit(c: dict, jd: str) -> tuple[float, str]:
    title = (c.get("current_title") or c.get("headline") or "").lower()
    jd_lower = jd.lower()
    tier_score, tier_label = 0.4, "unknown"
    for keyword, score in _TITLE_TIERS.items():
        if keyword in title and score > tier_score:
            tier_score, tier_label = score, keyword
    if jd_lower:
        title_tokens = set(title.split())
        jd_tokens = set(jd_lower.split())
        overlap = len(title_tokens & jd_tokens) / max(1, len(jd_tokens))
        tier_score = 0.6 * tier_score + 0.4 * min(1.0, overlap * 3)
    return min(1.0, tier_score), tier_label


def _skills_score(c: dict, jd: str) -> float:
    skills = c.get("skills", []) or []
    if not skills:
        return 0.0
    jd_lower = jd.lower()
    weighted = 0.0
    total_weight = 0.0
    for s in skills:
        name = str(s.get("name", "")).lower()
        prof = str(s.get("proficiency", "intermediate")).lower()
        endorsements = int(s.get("endorsements", 0) or 0)
        prof_weight = {"expert": 1.0, "advanced": 0.85, "intermediate": 0.6, "beginner": 0.3}.get(prof, 0.6)
        endorse_boost = min(1.0, endorsements / 20.0)
        skill_value = prof_weight * (0.7 + 0.3 * endorse_boost)
        if jd_lower and name and name in jd_lower:
            skill_value *= 1.5
        weighted += skill_value
        total_weight += 1.0
    return min(1.0, weighted / max(1.0, total_weight) * 1.1)


def _career_score(c: dict) -> float:
    career = c.get("career_history", []) or []
    if not career:
        return 0.0
    upward = 0
    for i, role in enumerate(career[:-1]):
        next_role = career[i + 1]
        cur_t = str(role.get("title", "")).lower()
        nxt_t = str(next_role.get("title", "")).lower()
        cur_seniority = max((s for k, s in _TITLE_TIERS.items() if k in cur_t), default=0.4)
        nxt_seniority = max((s for k, s in _TITLE_TIERS.items() if k in nxt_t), default=0.4)
        if nxt_seniority >= cur_seniority:
            upward += 1
    trajectory = upward / max(1, len(career) - 1) if len(career) > 1 else 0.6
    avg_tenure = statistics.mean(
        int(e.get("duration_months", 0) or 0) for e in career
    )
    stability = min(1.0, avg_tenure / 24.0)
    return 0.6 * trajectory + 0.4 * stability


def _behavioral_score(c: dict) -> float:
    rrr = float(c.get("recruiter_response_rate", 0) or 0)
    pcs = float(c.get("profile_completeness_score", 0) or 0)
    icr = float(c.get("interview_completion_rate", 0) or 0)
    return min(1.0, 0.4 * rrr + 0.3 * pcs + 0.3 * icr)


def _experience_score(years: float) -> float:
    if 5 <= years <= 9: return 1.0
    if 4 <= years <= 10: return 0.85
    if 3 <= years <= 12: return 0.6
    return 0.3


def _location_score(c: dict) -> tuple[float, str]:
    if c.get("willing_to_relocate"):
        return 1.0, "willing_to_relocate"
    if c.get("open_to_work_flag"):
        return 0.8, "open_to_work"
    loc = str(c.get("location", "")).lower()
    if loc:
        return 0.6, "located"
    return 0.3, "unknown"


def _education_score(c: dict) -> float:
    education = c.get("education", []) or []
    if not education:
        return 0.4
    best = max(
        (_EDU_TIER_SCORES.get(str(e.get("tier", "")).lower().replace(" ", "_"), 0.4) for e in education),
        default=0.4,
    )
    return best


# === Main entrypoint ===
def score_candidate(ctx: FunctionContext, data: ScoreCandidateInput) -> ScoreCandidateResult:
    # Prefer structured candidate dict; fall back to text-only degraded mode.
    c = data.candidate or {}
    if not c and data.resume_text:
        c = {
            "candidate_id": "CAND_INTAKE",
            "headline": data.resume_text[:200],
            "summary": data.resume_text,
        }
    if not c.get("candidate_id"):
        c["candidate_id"] = "CAND_INTAKE"

    jd = data.jd_text or ""

    # Component scores.
    title_fit, title_tier = _title_fit(c, jd)
    skills = _skills_score(c, jd)
    career = _career_score(c)
    behavioral = _behavioral_score(c)
    experience = _experience_score(float(c.get("years_of_experience", 0) or 0))
    location, location_bucket = _location_score(c)
    education = _education_score(c)

    base = (
        WEIGHTS["title_fit"] * title_fit
        + WEIGHTS["skills"] * skills
        + WEIGHTS["career"] * career
        + WEIGHTS["behavioral"] * behavioral
        + WEIGHTS["experience"] * experience
        + WEIGHTS["location"] * location
        + WEIGHTS["education"] * education
    )

    # Honeypot.
    flags = _honeypot_evaluate(c)
    n_flags = len(flags)
    hp_mult = _honeypot_multiplier(n_flags)
    honeypot_flag = n_flags >= HONEYPOT_REJECT_MIN_FLAGS
    honeypot_reason = " ".join(_HONEYPOT_REASONS.get(f, f) for f in flags)

    # Cross-encoder shell — neutral in sandbox (documented degraded mode).
    ce_norm = NEUTRAL_CROSS_ENC
    ce_factor = CE_FLOOR + CE_SPAN * ce_norm
    final = base * hp_mult * ce_factor

    reasoning = (
        f"Candidate scored {round(final, 3)}: title_fit={round(title_fit, 2)}, "
        f"skills={round(skills, 2)}, behavioral={round(behavioral, 2)}, "
        f"experience={round(experience, 2)}, location={round(location, 2)}. "
        f"Honeypot: {n_flags} rule(s) triggered."
    )

    return ScoreCandidateResult(
        candidate_id=str(c["candidate_id"]),
        score=round(final, SCORE_DECIMALS),
        score_breakdown={
            "base": round(base, SCORE_DECIMALS),
            "title_fit": round(title_fit, SCORE_DECIMALS),
            "title_tier": title_tier,
            "skills": round(skills, SCORE_DECIMALS),
            "career": round(career, SCORE_DECIMALS),
            "behavioral": round(behavioral, SCORE_DECIMALS),
            "experience": round(experience, SCORE_DECIMALS),
            "location": round(location, SCORE_DECIMALS),
            "location_bucket": location_bucket,
            "education": round(education, SCORE_DECIMALS),
            "cross_enc_norm": ce_norm,
            "cross_encoder_used": False,
            "honeypot_multiplier": hp_mult,
            "final": round(final, SCORE_DECIMALS),
        },
        honeypot_flag=honeypot_flag,
        honeypot_reason=honeypot_reason,
        honeypot_flags=flags,
        honeypot_n_flags=n_flags,
        reasoning=reasoning,
    )
