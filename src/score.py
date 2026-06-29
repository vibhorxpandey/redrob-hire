"""Single-candidate scoring wrapper — the one clean entrypoint the Lemma
``scorer`` agent calls.

``score_candidate(resume, jd_text)`` runs the *existing* redrob-ranker pipeline
on ONE candidate and returns a plain ``dict`` ready to write into a Lemma
``candidates`` row. It does **not** modify any underlying logic: it builds a
:class:`~src.io.Candidate`, then calls :func:`src.honeypot.evaluate`,
:func:`src.reranker.score_pairs`, and :func:`src.scorer.score_candidate`
exactly as the corpus pipeline does, and packages the breakdown.

Why a single-candidate path differs from the 100K corpus run
------------------------------------------------------------
* BM25 and dense (BGE) retrieval are *corpus* operations — they rank a pool
  against each other. With a single candidate there is nothing to retrieve
  against, so those stages are skipped. The honeypot rules, the rule-based
  component scorers, and the cross-encoder are all *per-candidate* and run
  unchanged.
* :func:`src.reranker.normalize_scores` min-max normalizes across a pool; for a
  lone pair it collapses to a neutral 0.5. Instead we feed the cross-encoder's
  raw sigmoid relevance (already in ``[0, 1]``) straight in as
  ``cross_enc_norm`` — the meaningful single-candidate analogue. When the
  cross-encoder backend is unavailable we fall back to the scorer's neutral
  default, exactly like the corpus pipeline's degraded mode.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Optional, Union

from . import honeypot, reranker
from .io import Candidate
from .reasoning import generate as _generate_reasoning
from .scorer import SCORE_DECIMALS
from .scorer import score_candidate as _score_breakdown

ResumeInput = Union[str, dict, Candidate]

# A candidate auto-rejects when it trips at least this many honeypot rules.
# 2+ flags maps to the pipeline's heavily-penalized band (multiplier <= 0.3);
# a single soft flag (multiplier 0.85) is left to fall through to human review.
HONEYPOT_REJECT_MIN_FLAGS = 2

# Human-readable explanation for each structural honeypot rule.
_HONEYPOT_REASONS: dict[str, str] = {
    "rule1_tenure_exceeds_experience": "Total career tenure exceeds what the stated years of experience allow.",
    "rule2_strong_skills_too_short": "Several 'expert/advanced' skills were held for only a few months.",
    "rule3_skill_spam_low_endorsements": "Long skill list with near-zero endorsements (keyword stuffing).",
    "rule4_no_real_tenure": "Claims experience but no role has any recorded duration.",
    "rule5_education_span_too_long": "An education entry spans an implausibly long period (>8 years).",
    "rule6_response_without_activity": "High recruiter-response rate with zero applications and zero profile views.",
}


def _honeypot_reason(flags: tuple[str, ...]) -> str:
    """Join the human-readable descriptions for the triggered honeypot rules."""
    return " ".join(_HONEYPOT_REASONS.get(f, f) for f in flags)


def _coerce_candidate(resume: ResumeInput, candidate_id: str) -> Candidate:
    """Normalize the wrapper input into a :class:`Candidate`.

    Accepts (in order of fidelity):
      * a :class:`Candidate` — used as-is;
      * a ``dict`` — a structured candidate record (nested or flat schema);
      * a ``str`` that parses as a JSON object — treated as a structured record;
      * any other ``str`` — a free-text resume; the text is placed in
        ``headline``/``summary`` so the cross-encoder and title/keyword signals
        still fire. (Structural honeypot rules and the rule-based component
        scorers need parsed fields — endorsements, durations, dates — so
        free-text input yields cross-encoder relevance but near-zero component
        scores. Prefer structured input when those signals matter.)
    """
    if isinstance(resume, Candidate):
        return resume
    if isinstance(resume, dict):
        data = dict(resume)
        data.setdefault("candidate_id", candidate_id)
        return Candidate.model_validate(data)
    if isinstance(resume, str):
        text = resume.strip()
        if text.startswith("{"):
            try:
                obj = json.loads(text)
            except (json.JSONDecodeError, ValueError):
                obj = None
            if isinstance(obj, dict):
                obj.setdefault("candidate_id", candidate_id)
                return Candidate.model_validate(obj)
        return Candidate.model_validate(
            {"candidate_id": candidate_id, "headline": text[:200], "summary": text}
        )
    raise TypeError(f"Unsupported resume input type: {type(resume).__name__}")


def _cross_encoder_relevance(candidate: Candidate, jd_text: str) -> Optional[float]:
    """Raw cross-encoder relevance in ``[0, 1]`` for this candidate vs the JD,
    or ``None`` when no JD is given or the cross-encoder is unavailable (caller
    then uses the scorer's neutral default).

    ``is_available()`` only confirms torch imports — the model still has to load
    on first use, which can fail in a runtime with no model cache and no network
    (or under a transient HF rate-limit). Any such failure degrades to the same
    neutral path as a missing backend rather than crashing the whole score; this
    is the pipeline's documented degraded mode, kept entirely in the wrapper."""
    if not jd_text or not jd_text.strip():
        return None
    if not reranker.is_available():
        return None
    try:
        raw = reranker.score_pairs(jd_text, [candidate.synthesized_text()])
    except Exception:
        return None
    if raw.size == 0:
        return None
    return float(raw[0])  # score_pairs already squashes logits to [0, 1]


def score_candidate(
    resume: ResumeInput,
    jd_text: str = "",
    *,
    as_of: Optional[date] = None,
    candidate_id: str = "CAND_INTAKE",
    honeypot_min_flags: int = HONEYPOT_REJECT_MIN_FLAGS,
) -> dict[str, Any]:
    """Score one candidate against one job description.

    Args:
        resume: A free-text resume, a structured candidate dict / JSON string,
            or a :class:`Candidate` (see :func:`_coerce_candidate`).
        jd_text: The job-description text used for cross-encoder relevance.
        as_of: Reference date for recency/activity signals (default: today).
        candidate_id: Id to assign when the input has none of its own.
        honeypot_min_flags: Honeypot rule count at/above which ``honeypot_flag``
            is set (i.e. the candidate auto-rejects).

    Returns:
        A JSON-serializable dict with: ``candidate_id``, ``score`` (float),
        ``score_breakdown`` (dict), ``honeypot_flag`` (bool),
        ``honeypot_reason`` (str), ``honeypot_flags`` (list), and ``reasoning``.
    """
    as_of = as_of or date.today()
    candidate = _coerce_candidate(resume, candidate_id)

    ce = _cross_encoder_relevance(candidate, jd_text)
    if ce is None:
        breakdown = _score_breakdown(candidate, as_of)  # neutral cross_enc_norm
        cross_encoder_used = False
    else:
        breakdown = _score_breakdown(candidate, as_of, cross_enc_norm=ce)
        cross_encoder_used = True

    flags = breakdown.honeypot_flags
    n_flags = len(flags)
    honeypot_flag = n_flags >= honeypot_min_flags

    return {
        "candidate_id": candidate.candidate_id,
        "score": round(breakdown.final, SCORE_DECIMALS),
        "score_breakdown": {
            "base": breakdown.base,
            "title_fit": breakdown.title_fit,
            "title_tier": breakdown.title_tier,
            "skills": breakdown.skills,
            "career": breakdown.career,
            "behavioral": breakdown.behavioral,
            "experience": breakdown.experience,
            "location": breakdown.location,
            "location_bucket": breakdown.location_bucket,
            "education": breakdown.education,
            "cross_enc_norm": breakdown.cross_enc_norm,
            "cross_encoder_used": cross_encoder_used,
            "honeypot_multiplier": breakdown.honeypot_multiplier,
            "final": breakdown.final,
        },
        "honeypot_flag": honeypot_flag,
        "honeypot_reason": _honeypot_reason(flags),
        "honeypot_flags": list(flags),
        "honeypot_n_flags": n_flags,
        "reasoning": _generate_reasoning(candidate, breakdown, rank=1),
    }
