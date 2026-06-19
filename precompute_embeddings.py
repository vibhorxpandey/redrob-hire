#!/usr/bin/env python
"""OFFLINE embedding precompute — produces artifacts/*.npy for Stage-2 dense
retrieval. Run once (no time budget); rank.py only loads the .npy files.

Usage:
    python precompute_embeddings.py --candidates bundle/candidates.jsonl --out artifacts/

Requires sentence-transformers + torch (CPU). On interpreters without a torch
wheel (e.g. Python 3.14 at build time) this script cannot run — use a 3.10-3.12
environment to generate the artifacts, then copy them into artifacts/.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from src import dense
from src.config import load_yaml
from src.io import iter_any

LOG_FORMAT = "%(asctime)s %(levelname)s: %(message)s"
logger = logging.getLogger("precompute")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute candidate + JD embeddings.")
    p.add_argument("--candidates", required=True, help="Path to candidates .jsonl/.json")
    p.add_argument("--out", default="artifacts/", help="Output artifacts directory")
    p.add_argument("--batch-size", type=int, default=128)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    args = parse_args(argv)

    if not dense.is_available():
        logger.error(
            "sentence-transformers/torch unavailable in this interpreter. "
            "Generate artifacts on a Python 3.10-3.12 env, then copy into %s",
            args.out,
        )
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Candidate passage embeddings (streamed to bound memory).
    ids: list[str] = []
    texts: list[str] = []
    for c in iter_any(args.candidates):
        ids.append(c.candidate_id)
        texts.append(c.embedding_text())
    logger.info("Embedding %d candidate passages with %s", len(texts), dense.MODEL_NAME)

    embeddings = np.zeros((len(texts), dense.EMBED_DIM), dtype=np.float32)
    bs = args.batch_size
    for start in range(0, len(texts), bs):
        chunk = texts[start : start + bs]
        embeddings[start : start + len(chunk)] = dense.embed_texts(chunk, is_query=False, batch_size=bs)
        if start % (bs * 50) == 0:
            logger.info("  ... %d / %d", start, len(texts))

    np.save(out_dir / dense.CANDIDATE_EMB_FILE, embeddings)
    (out_dir / dense.CANDIDATE_IDS_FILE).write_text("\n".join(ids) + "\n", encoding="utf-8")
    logger.info("Saved candidate embeddings %s and ids", embeddings.shape)

    # 2. JD query-bank embeddings (query instruction prefix applied inside embed_texts).
    jd_queries = load_yaml("jd_queries.yaml")["queries"]
    jd_emb = dense.embed_texts(jd_queries, is_query=True)
    np.save(out_dir / dense.JD_QUERY_EMB_FILE, jd_emb.astype(np.float32))
    logger.info("Saved JD query embeddings %s", jd_emb.shape)

    logger.info("Done. Artifacts in %s", out_dir.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
