"""End-to-end ranking pipeline orchestration (Stages 1-4).

Kept separate from the ``rank.py`` CLI so it is unit-testable. Heavy ML stages
(dense retrieval, cross-encoder) are optional: when their backends or artifacts
are unavailable the pipeline degrades to BM25 retrieval + a neutral
cross-encoder factor, still producing a valid, deterministic ranking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from . import dense, reranker
from .behavioral import days_since_active
from .honeypot import evaluate as honeypot_eval
from .io import Candidate
from .lexical import LexicalIndex, jd_query_tokens
from .reasoning import generate as generate_reasoning
from .scorer import ScoreBreakdown, score_candidate, sort_key
from .title import title_fit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineConfig:
    activity_window_days: int = 180
    honeypot_hardkill_flags: int = 4
    drop_zero_title_fit: bool = True
    stage2_keep: int = 250          # survivors carried into the cross-encoder
    bm25_weight: float = 0.5
    dense_weight: float = 0.5
    top_n: int = 100


@dataclass
class RankedRow:
    rank: int
    candidate: Candidate
    breakdown: ScoreBreakdown
    reasoning: str


@dataclass
class PipelineStats:
    n_input: int = 0
    n_after_coarse: int = 0
    n_after_stage2: int = 0
    dense_used: bool = False
    reranker_used: bool = False
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 1 — coarse filter
# ---------------------------------------------------------------------------

def coarse_filter(
    candidates: list[Candidate], as_of: date, cfg: PipelineConfig
) -> list[Candidate]:
    """Drop honeypot hard-kills, inactive profiles, and pure Tier-D titles."""
    survivors: list[Candidate] = []
    for c in candidates:
        if honeypot_eval(c).n_flags >= cfg.honeypot_hardkill_flags:
            continue
        # Activity gate only applies when we actually know the last-active date.
        if c.last_active_date is not None:
            if days_since_active(c, as_of) > cfg.activity_window_days:
                continue
        if cfg.drop_zero_title_fit and title_fit(c) == 0.0:
            continue
        survivors.append(c)
    return survivors


# ---------------------------------------------------------------------------
# Stage 2 — lexical + dense retrieval
# ---------------------------------------------------------------------------

def stage2_retrieve(
    survivors: list[Candidate],
    cfg: PipelineConfig,
    dense_scores: Optional[dict[str, float]],
) -> list[Candidate]:
    """Fuse BM25 and (optional) dense max-pool scores; keep the top ``stage2_keep``."""
    if not survivors:
        return []
    idx = LexicalIndex.build(survivors)
    bm25 = idx.normalized_scores(jd_query_tokens())

    if dense_scores:
        dvec = np.array([dense_scores.get(c.candidate_id, 0.0) for c in survivors])
        fusion = cfg.bm25_weight * bm25 + cfg.dense_weight * dvec
    else:
        fusion = bm25

    keep = min(cfg.stage2_keep, len(survivors))
    order = np.lexsort((np.arange(len(survivors)), -fusion))[:keep]
    return [survivors[i] for i in order]


# ---------------------------------------------------------------------------
# Stage 3 — cross-encoder rerank
# ---------------------------------------------------------------------------

def stage3_cross_encode(
    candidates: list[Candidate], jd_text: str
) -> tuple[dict[str, float], bool]:
    """Return {candidate_id: cross_enc_norm}. If the cross-encoder is
    unavailable, return a neutral 0.5 for every candidate (degraded mode)."""
    if not candidates:
        return {}, False
    if not reranker.is_available():
        logger.warning("Cross-encoder unavailable — using neutral cross_enc_norm=0.5")
        return {c.candidate_id: 0.5 for c in candidates}, False

    texts = [c.synthesized_text() for c in candidates]
    raw = reranker.score_pairs(jd_text, texts)
    norm = reranker.normalize_scores(raw)
    return {c.candidate_id: float(s) for c, s in zip(candidates, norm)}, True


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _load_dense_scores(artifacts_dir: Optional[str | Path]) -> Optional[dict[str, float]]:
    if artifacts_dir is None:
        return None
    d = Path(artifacts_dir)
    if not (d / dense.CANDIDATE_EMB_FILE).is_file():
        logger.info("No dense artifacts in %s — skipping dense retrieval", d)
        return None
    try:
        return dense.DenseIndex.load(d).id_to_score()
    except Exception as exc:  # noqa: BLE001 — degrade to BM25-only
        logger.warning("Failed to load dense artifacts (%s) — skipping", exc)
        return None


def run(
    candidates: Iterable[Candidate],
    *,
    as_of: date,
    jd_text: str,
    artifacts_dir: Optional[str | Path] = None,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[list[RankedRow], PipelineStats]:
    """Run the full pipeline and return the ranked rows plus run statistics."""
    cands = list(candidates)
    stats = PipelineStats(n_input=len(cands))

    survivors = coarse_filter(cands, as_of, cfg)
    stats.n_after_coarse = len(survivors)
    logger.info("Stage 1 coarse filter: %d -> %d", stats.n_input, stats.n_after_coarse)

    dense_scores = _load_dense_scores(artifacts_dir)
    stats.dense_used = dense_scores is not None

    stage2 = stage2_retrieve(survivors, cfg, dense_scores)
    stats.n_after_stage2 = len(stage2)
    logger.info("Stage 2 retrieval: %d -> %d", stats.n_after_coarse, stats.n_after_stage2)

    ce_scores, ce_used = stage3_cross_encode(stage2, jd_text)
    stats.reranker_used = ce_used
    logger.info("Stage 3 cross-encoder: used=%s over %d candidates", ce_used, len(stage2))

    breakdowns = [
        score_candidate(c, as_of, ce_scores.get(c.candidate_id, 0.5)) for c in stage2
    ]
    ranked = sorted(zip(breakdowns, stage2), key=lambda pair: sort_key(pair[0]))
    top = ranked[: cfg.top_n]

    rows: list[RankedRow] = []
    for rank, (bd, cand) in enumerate(top, start=1):
        rows.append(RankedRow(rank, cand, bd, generate_reasoning(cand, bd, rank)))
    logger.info("Stage 4 produced %d ranked rows", len(rows))
    return rows, stats
