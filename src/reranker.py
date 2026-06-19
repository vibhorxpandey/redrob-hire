"""Stage-3 cross-encoder rerank with BAAI/bge-reranker-base.

Scores (JD_text, candidate_synthesized_text) pairs. This is the most accurate
retrieval signal and therefore dominates the retrieval shell in the final
score. ~150ms/pair on CPU; we rerank only the Stage-2 survivors (~500).

Like :mod:`dense`, the model is lazy and guarded by :func:`is_available` so the
pipeline degrades gracefully (cross-encoder factor falls back to a neutral
value) when torch/sentence-transformers is unavailable.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-reranker-base"
RANDOM_SEED = 42


def is_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001 — any import/runtime failure means unavailable
        logger.info("Cross-encoder unavailable: %s", exc)
        return False
    return True


@lru_cache(maxsize=1)
def _model():
    import torch
    from sentence_transformers import CrossEncoder

    torch.manual_seed(RANDOM_SEED)
    logger.info("Loading cross-encoder %s on CPU", MODEL_NAME)
    return CrossEncoder(MODEL_NAME, device="cpu", max_length=512)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def score_pairs(jd_text: str, candidate_texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Return a relevance score in [0, 1] for each candidate text vs the JD.

    Raises:
        RuntimeError: if the cross-encoder backend is unavailable.
    """
    if not is_available():
        raise RuntimeError("cross-encoder backend not available")
    if not candidate_texts:
        return np.zeros(0, dtype=np.float64)
    model = _model()
    pairs = [(jd_text, t) for t in candidate_texts]
    raw = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    raw = np.asarray(raw, dtype=np.float64)
    # bge-reranker emits logits; squash to [0, 1].
    return _sigmoid(raw)


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize cross-encoder scores to [0, 1] (cross_enc_norm).
    Constant input -> all 0.5 (neutral)."""
    if scores.size == 0:
        return scores
    lo, hi = float(scores.min()), float(scores.max())
    if hi <= lo:
        return np.full_like(scores, 0.5)
    return (scores - lo) / (hi - lo)
