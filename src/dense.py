"""Stage-2 dense retrieval with a BGE bi-encoder.

Candidate embeddings are PRECOMPUTED OFFLINE (see ``precompute_embeddings.py``)
into ``artifacts/``. At rank-time we only load ``.npy`` matrices and do a numpy
matmul against the JD query-bank embeddings, then MAX-POOL across queries so a
candidate matching *any* JD facet scores well.

sentence-transformers / torch may be unavailable (e.g. on Python 3.14 with no
torch wheels). All model loading is lazy and guarded by :func:`is_available`;
the pipeline degrades to BM25-only retrieval when the bi-encoder cannot load.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
RANDOM_SEED = 42
# BGE retrieval convention: queries get an instruction prefix, passages do not.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

CANDIDATE_EMB_FILE = "candidate_embeddings.npy"
CANDIDATE_IDS_FILE = "candidate_ids.txt"
JD_QUERY_EMB_FILE = "jd_query_embeddings.npy"


def is_available() -> bool:
    """True if sentence-transformers (and its torch backend) can be imported."""
    try:
        import sentence_transformers  # noqa: F401
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001 — any import/runtime failure means unavailable
        logger.info("Dense bi-encoder unavailable: %s", exc)
        return False
    return True


@lru_cache(maxsize=1)
def _model():
    """Lazily load and cache the bi-encoder with a fixed seed."""
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    logger.info("Loading bi-encoder %s on CPU", MODEL_NAME)
    return SentenceTransformer(MODEL_NAME, device="cpu")


def embed_texts(
    texts: list[str],
    *,
    is_query: bool,
    batch_size: int = 64,
) -> np.ndarray:
    """Embed texts to L2-normalized float32 vectors (shape (N, EMBED_DIM)).

    Raises:
        RuntimeError: if the bi-encoder backend is unavailable.
    """
    if not is_available():
        raise RuntimeError("sentence-transformers/torch not available for embedding")
    model = _model()
    payload = [QUERY_INSTRUCTION + t for t in texts] if is_query else list(texts)
    emb = model.encode(
        payload,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(emb, dtype=np.float32)


@dataclass
class DenseIndex:
    candidate_embeddings: np.ndarray  # (N, d), L2-normalized
    candidate_ids: list[str]
    jd_query_embeddings: np.ndarray   # (Q, d), L2-normalized

    @classmethod
    def load(cls, artifacts_dir: str | Path) -> "DenseIndex":
        d = Path(artifacts_dir)
        cand = np.load(d / CANDIDATE_EMB_FILE)
        jd = np.load(d / JD_QUERY_EMB_FILE)
        ids = (d / CANDIDATE_IDS_FILE).read_text(encoding="utf-8").splitlines()
        ids = [i for i in ids if i != ""]
        if cand.shape[0] != len(ids):
            raise ValueError(
                f"embedding/id count mismatch: {cand.shape[0]} vs {len(ids)}"
            )
        return cls(cand.astype(np.float32), ids, jd.astype(np.float32))

    def maxpool_scores(self) -> np.ndarray:
        """Cosine similarity of each candidate vs all JD queries, max-pooled
        across queries and clipped to [0, 1]. Returns shape (N,)."""
        sims = self.candidate_embeddings @ self.jd_query_embeddings.T  # (N, Q)
        pooled = sims.max(axis=1)
        return np.clip(pooled, 0.0, 1.0)

    def id_to_score(self) -> dict[str, float]:
        scores = self.maxpool_scores()
        return {cid: float(s) for cid, s in zip(self.candidate_ids, scores)}
