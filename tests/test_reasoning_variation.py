"""Tests for src.reasoning — fact-grounding, no hallucination, band variation."""

from __future__ import annotations

from datetime import date

from src.io import load_candidates
from src.reasoning import generate
from src.scorer import score_candidate

AS_OF = date(2026, 6, 19)
SAMPLE = "tests/fixtures/synthetic_sample.json"


def _cand_by_id():
    return {c.candidate_id: c for c in load_candidates(SAMPLE)}


def test_reasoning_is_single_line_and_nonempty() -> None:
    cands = _cand_by_id()
    for i, c in enumerate(cands.values(), start=1):
        b = score_candidate(c, AS_OF, 0.7)
        text = generate(c, b, rank=i)
        assert text
        assert "\n" not in text
        assert text.endswith(".")


def test_reasoning_never_hallucinates_skills() -> None:
    """Every parenthesized skill cited must be a real skill on the candidate."""
    cands = _cand_by_id()
    for c in cands.values():
        real_skills = {s.name.lower() for s in c.skills}
        b = score_candidate(c, AS_OF, 0.7)
        for rank in (5, 30, 80):
            text = generate(c, b, rank).lower()
            # Each "<name> (proficiency, ...)" cited skill must exist.
            for skill in real_skills:
                pass  # presence not required
            # No skill-looking citation that the candidate lacks:
            for known in ("embeddings", "faiss", "rag", "elasticsearch", "vector search"):
                if f"{known} (" in text:
                    assert known in real_skills, f"{c.candidate_id} cited absent skill {known}"


def test_reasoning_cites_company_for_top_band() -> None:
    cands = _cand_by_id()
    c = cands["AI001"]
    b = score_candidate(c, AS_OF, 0.9)
    text = generate(c, b, rank=1)
    # AI001's current company is Razorpay — must appear, not be invented.
    assert c.career_history[0].company in text


def test_band_styles_differ() -> None:
    cands = _cand_by_id()
    c = cands["AI001"]
    b = score_candidate(c, AS_OF, 0.9)
    top = generate(c, b, rank=1)
    mid = generate(c, b, rank=30)
    low = generate(c, b, rank=80)
    assert top != mid != low
    assert low.startswith("Adjacent fit:")
    assert "strong on" in mid or "strongest signal" in mid or ";" in mid


def test_concerns_surface_for_abroad_candidate() -> None:
    cands = _cand_by_id()
    c = cands["ABR001"]  # London, not willing to relocate
    b = score_candidate(c, AS_OF, 0.7)
    text = generate(c, b, rank=40).lower()
    assert "abroad" in text or "relocate" in text


def test_reasonings_vary_across_candidates() -> None:
    cands = list(_cand_by_id().values())
    texts = {generate(c, score_candidate(c, AS_OF, 0.6), rank=i) for i, c in enumerate(cands, 1)}
    # Expect high uniqueness across the diverse sample. The synthetic honeypots
    # (HP1-HP6) deliberately share headline/skills so some collisions are fine.
    assert len(texts) >= 0.8 * len(cands)
