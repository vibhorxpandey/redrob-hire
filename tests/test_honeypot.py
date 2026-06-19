"""Tests for src.honeypot — every structural rule plus the multiplier ladder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.honeypot import HoneypotResult, evaluate, honeypot_multiplier
from src.io import Candidate

FIXTURE = Path(__file__).parent / "fixtures" / "honeypot_examples.json"


def _load_examples() -> list[dict]:
    with FIXTURE.open(encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.parametrize("example", _load_examples(), ids=lambda e: e["_label"])
def test_expected_flag_count(example: dict) -> None:
    cand = Candidate.model_validate(example)
    result = evaluate(cand)
    assert result.n_flags == example["_expected_flags"], (
        f"{example['_label']}: got {result.triggered}"
    )


def test_clean_profile_has_full_multiplier() -> None:
    examples = {e["_label"]: e for e in _load_examples()}
    cand = Candidate.model_validate(examples["clean_no_flags"])
    assert evaluate(cand).multiplier == 1.0


def test_specific_rules_fire_by_name() -> None:
    examples = {e["_label"]: e for e in _load_examples()}
    expected = {
        "rule1_tenure": "rule1_tenure_exceeds_experience",
        "rule2_short_strong_skills": "rule2_strong_skills_too_short",
        "rule3_skill_spam": "rule3_skill_spam_low_endorsements",
        "rule4_no_tenure": "rule4_no_real_tenure",
        "rule5_education_span": "rule5_education_span_too_long",
        "rule6_response_no_activity": "rule6_response_without_activity",
    }
    for label, rule_name in expected.items():
        cand = Candidate.model_validate(examples[label])
        assert rule_name in evaluate(cand).triggered


def test_hard_kill_multiplier_is_zero() -> None:
    examples = {e["_label"]: e for e in _load_examples()}
    cand = Candidate.model_validate(examples["multi_flag_hard_kill"])
    result = evaluate(cand)
    assert result.n_flags >= 4
    assert result.multiplier == 0.0


@pytest.mark.parametrize(
    "n_flags, expected",
    [(0, 1.0), (1, 0.85), (2, 0.3), (3, 0.3), (4, 0.0), (7, 0.0)],
)
def test_multiplier_ladder(n_flags: int, expected: float) -> None:
    assert honeypot_multiplier(n_flags) == expected


def test_result_is_frozen() -> None:
    result = HoneypotResult(triggered=("rule1_tenure_exceeds_experience",))
    with pytest.raises(Exception):
        result.triggered = ()  # type: ignore[misc]
