#!/usr/bin/env python
"""ONE-COMMAND ENTRYPOINT — rank candidates against the JD and write submission.csv.

Usage:
    python rank.py --candidates bundle/candidates.jsonl \
        --jd bundle/job_description.md \
        --artifacts artifacts/ \
        --out submission.csv

Deterministic: same input -> same output. Heavy ML stages are optional and the
pipeline degrades gracefully when their backends/artifacts are missing.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from datetime import date
from pathlib import Path

from dateutil import parser as date_parser

from src.config import load_yaml
from src.io import iter_any
from src.pipeline import PipelineConfig, RankedRow, run
from src.scorer import SCORE_DECIMALS

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
CSV_COLUMNS = ["candidate_id", "rank", "score", "reasoning"]


def build_jd_text(jd_path: Path | None) -> str:
    """Return the JD text used for cross-encoder reranking.

    We deliberately prefer the curated ``rerank_text`` in data/jd_queries.yaml
    over the raw job_description.md: the cross-encoder only sees ~512 tokens, and
    the raw JD's first 512 tokens are narrative preamble, not requirements. The
    ``--jd`` file is still accepted (provenance / human reference) and appended
    only if no curated text exists."""
    cfg = load_yaml("jd_queries.yaml")
    rerank_text = cfg.get("rerank_text")
    if rerank_text:
        return rerank_text.strip()
    if jd_path is not None and jd_path.is_file():
        logging.getLogger(__name__).warning(
            "No rerank_text in jd_queries.yaml — falling back to raw JD (may truncate)."
        )
        return jd_path.read_text(encoding="utf-8").strip()
    return cfg.get("job_title", "Senior AI Engineer") + ". " + " ".join(cfg["queries"])


def write_submission(rows: list[RankedRow], out_path: Path) -> None:
    """Write the ranked rows to CSV in the validator's expected format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for row in rows:
            writer.writerow(
                [
                    row.candidate.candidate_id,
                    row.rank,
                    f"{row.breakdown.final:.{SCORE_DECIMALS}f}",
                    row.reasoning,
                ]
            )


def _honeypot_rate(rows: list[RankedRow]) -> float:
    if not rows:
        return 0.0
    flagged = sum(1 for r in rows if r.breakdown.honeypot_flags)
    return flagged / len(rows)


def print_top(rows: list[RankedRow], n: int = 10) -> None:
    print(f"\n=== Top {min(n, len(rows))} ===")
    for row in rows[:n]:
        b = row.breakdown
        print(
            f"#{row.rank:>3} {row.candidate.candidate_id:<10} "
            f"score={b.final:.4f} tier={b.title_tier} "
            f"(title={b.title_fit:.2f} skill={b.skills:.2f} "
            f"career={b.career:.2f} behav={b.behavioral:.2f} ce={b.cross_enc_norm:.2f})"
        )
        print(f"      {row.reasoning}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rank candidates against the Redrob JD.")
    p.add_argument("--candidates", required=True, help="Path to candidates .jsonl or sample .json")
    p.add_argument("--jd", default="bundle/job_description.md", help="Path to JD markdown")
    p.add_argument("--artifacts", default="artifacts/", help="Dir with precomputed embeddings")
    p.add_argument("--out", default="submission.csv", help="Output CSV path")
    p.add_argument("--as-of", default=None, help="Reference date YYYY-MM-DD (default: today)")
    p.add_argument("--top-n", type=int, default=100, help="Number of candidates to output")
    p.add_argument("--show", type=int, default=10, help="Print this many top rows")
    p.add_argument("--verbose", action="store_true", help="Verbose logging")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format=LOG_FORMAT
    )

    as_of = date_parser.parse(args.as_of).date() if args.as_of else date.today()
    jd_text = build_jd_text(Path(args.jd))
    artifacts = Path(args.artifacts) if args.artifacts else None

    cfg = PipelineConfig(top_n=args.top_n)
    rows, stats = run(
        iter_any(args.candidates),
        as_of=as_of,
        jd_text=jd_text,
        artifacts_dir=artifacts,
        cfg=cfg,
    )

    out_path = Path(args.out)
    write_submission(rows, out_path)

    print(
        f"\nInput={stats.n_input}  coarse={stats.n_after_coarse}  "
        f"stage2={stats.n_after_stage2}  dense={stats.dense_used}  "
        f"reranker={stats.reranker_used}"
    )
    print(f"Wrote {len(rows)} rows -> {out_path}")
    print(f"Honeypot rate in output: {_honeypot_rate(rows):.1%}")
    if len(rows) < args.top_n:
        print(
            f"WARNING: only {len(rows)} candidates ranked (< {args.top_n}). "
            "Expected with the small sample; the full 100K file yields 100."
        )
    print_top(rows, args.show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
