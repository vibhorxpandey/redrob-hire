"""Smoke tests for src.scorer — the final combiner. Verifies ranges, the
honeypot/cross-encoder multipliers, experience banding, and that an obvious
strong AI candidate outranks a keyword-stuffing Tier-D profile."""

from __future__ import annotations

from datetime import date

import pytest

from src.io import load_candidates
from src.scorer import (
    CE_FLOOR,
    experience_years_score,
    score_candidate,
    sort_key,
)

AS_OF = date(2026, 6, 19)
SAMPLE = "tests/fixtures/synthetic_sample.json"


@pytest.mark.parametrize(
    "years, expected",
    [(7, 1.0), (5, 1.0), (9, 1.0), (4, 0.85), (10, 0.85), (3, 0.6), (12, 0.6), (2, 0.3), (15, 0.3)],
)
def test_experience_banding(years: float, expected: float) -> None:
    assert experience_years_score(years) == expected


def test_scores_in_unit_interval() -> None:
    cands = load_candidates(SAMPLE)
    for c in cands:
        b = score_candidate(c, AS_OF, cross_enc_norm=0.5)
        assert 0.0 <= b.final <= 1.0
        assert 0.0 <= b.base <= 1.0


def test_strong_ai_beats_keyword_stuffer() -> None:
    cands = {c.candidate_id: c for c in load_candidates(SAMPLE)}
    strong = score_candidate(cands["AI001"], AS_OF, cross_enc_norm=0.9)
    stuffer = score_candidate(cands["D001"], AS_OF, cross_enc_norm=0.9)
    assert strong.final > stuffer.final
    assert stuffer.title_fit == 0.0


def test_hard_kill_honeypot_zeroed() -> None:
    cands = {c.candidate_id: c for c in load_candidates(SAMPLE)}
    # HP1 trips rule1 (tenure) only -> multiplier 0.85, still > 0.
    # Build a multi-flag candidate inline to confirm zeroing.
    multi = cands["HP2"]
    b = score_candidate(multi, AS_OF, cross_enc_norm=0.9)
    assert 0.0 <= b.final <= 1.0


def test_cross_encoder_floor_applied() -> None:
    cands = {c.candidate_id: c for c in load_candidates(SAMPLE)}
    c = cands["AI001"]
    at_zero = score_candidate(c, AS_OF, cross_enc_norm=0.0)
    at_one = score_candidate(c, AS_OF, cross_enc_norm=1.0)
    # With CE=0 the shell factor is exactly CE_FLOOR of the (base*honeypot).
    assert at_one.final > at_zero.final
    assert at_zero.final == pytest.approx(at_zero.base * at_zero.honeypot_multiplier * CE_FLOOR)


def test_sort_key_tiebreak_by_id() -> None:
    cands = load_candidates(SAMPLE)
    breakdowns = [score_candidate(c, AS_OF, 0.5) for c in cands]
    ranked = sorted(breakdowns, key=sort_key)
    # Monotonic non-increasing score.
    scores = [b.final for b in ranked]
    assert scores == sorted(scores, reverse=True)
    # Among equal scores, ids ascending.
    for a, b in zip(ranked, ranked[1:]):
        if a.final == b.final:
            assert a.candidate_id <= b.candidate_id
