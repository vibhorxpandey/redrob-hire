"""Gradio sandbox for the Redrob candidate ranker (HuggingFace Space).

Self-contained demo: upload a small candidate file (<=100 records, JSON array or
JSONL) or use the bundled sample. The full pipeline runs on CPU —
  filter -> BM25 -> bi-encoder (on-the-fly) -> cross-encoder -> component scoring
  -> reasoning.

It does NOT depend on the 100K artifacts/candidate_embeddings.npy: candidate
embeddings are computed on the fly (the bi-encoder does ~50 candidates/sec on
CPU, so <=100 records is a couple of seconds), paired with a pre-baked
jd_query_embeddings.npy shipped next to this file.

Deploy: run `bash sandbox/prepare_space.sh` from the repo root to vendor src/ and
data/ into this directory, then push the sandbox/ contents to your HF Space.
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

# Resolve the ranker package whether this file runs from the repo (src/ in the
# parent) or from a self-contained Space (src/ vendored next to this file).
ROOT = Path(__file__).resolve().parent          # Space root
REPO = ROOT.parent                              # repo root (local dev)
for _p in (ROOT, REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from src import dense  # noqa: E402
from src.config import load_yaml  # noqa: E402
from src.io import iter_any  # noqa: E402
from src.pipeline import PipelineConfig, run  # noqa: E402

logger = logging.getLogger(__name__)

JD_EMB = ROOT / "jd_query_embeddings.npy"          # pre-baked, shipped with the Space
DEFAULT_SAMPLE = REPO / "bundle" / "sample_candidates.json"  # local example
MAX_CANDIDATES = 100
COLUMNS = ["rank", "candidate_id", "score", "title", "company", "reasoning"]
_FALLBACK_JD = (
    "Senior AI Engineer: production embeddings-based retrieval, vector search, "
    "ranking / learning-to-rank, NDCG/MRR evaluation, cross-encoder reranking."
)


def _jd_text() -> str:
    """Curated cross-encoder JD text (the distilled rerank_text)."""
    try:
        rt = load_yaml("jd_queries.yaml").get("rerank_text")
        if rt:
            return rt.strip()
    except Exception as exc:  # noqa: BLE001 — fall back to a static JD
        logger.warning("Could not load rerank_text (%s); using fallback JD", exc)
    return _FALLBACK_JD


def _on_the_fly_artifacts(cands) -> Path | None:
    """Embed the uploaded candidates on the fly and pair them with the pre-baked
    JD-query embeddings in a temp artifacts dir. Returns None (BM25-only) if the
    bi-encoder or the pre-baked JD embeddings are unavailable."""
    if not JD_EMB.is_file() or not dense.is_available():
        return None
    try:
        emb = dense.embed_texts([c.embedding_text() for c in cands], is_query=False)
    except Exception as exc:  # noqa: BLE001 — degrade to BM25-only retrieval
        logger.warning("On-the-fly embedding failed (%s); BM25-only", exc)
        return None
    tmp = Path(tempfile.mkdtemp(prefix="redrob_space_"))
    np.save(tmp / dense.CANDIDATE_EMB_FILE, emb)
    (tmp / dense.CANDIDATE_IDS_FILE).write_text(
        "\n".join(c.candidate_id for c in cands) + "\n", encoding="utf-8"
    )
    shutil.copy(JD_EMB, tmp / dense.JD_QUERY_EMB_FILE)
    return tmp


def rank_sample(path: str | Path, top_n: int = 10) -> tuple[list[list], str]:
    """Core ranking — returns (table_rows, status). No Gradio dependency, so it
    is unit-testable and callable from the CLI."""
    cands = list(iter_any(path))[:MAX_CANDIDATES]
    if not cands:
        return [], "No valid candidates parsed from the input."
    tmp = _on_the_fly_artifacts(cands)
    try:
        rows, stats = run(
            cands,
            as_of=date.today(),
            jd_text=_jd_text(),
            artifacts_dir=tmp,
            cfg=PipelineConfig(top_n=top_n),
        )
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)

    table = [
        [
            r.rank,
            r.candidate.candidate_id,
            f"{r.breakdown.final:.4f}",
            r.candidate.effective_title,
            r.candidate.current_company,
            r.reasoning,
        ]
        for r in rows
    ]
    status = (
        f"input={stats.n_input}  coarse={stats.n_after_coarse}  "
        f"stage2={stats.n_after_stage2}  dense={stats.dense_used}  "
        f"reranker={stats.reranker_used}"
    )
    return table, status


def _rank_upload(file_obj, top_n) -> tuple[list[list], str]:
    path = Path(file_obj.name) if file_obj is not None else DEFAULT_SAMPLE
    if not Path(path).is_file():
        return [], "Upload a candidate JSON/JSONL file (<=100 records), or use the sample."
    return rank_sample(path, int(top_n))


def build_demo():
    """Construct the Gradio Blocks app (Gradio imported lazily)."""
    import gradio as gr

    with gr.Blocks(title="Redrob Ranker") as demo:
        gr.Markdown(
            "# Redrob Candidate Ranker — sandbox\n"
            "Upload up to 100 candidate records (JSON array or JSONL; schema in "
            "`candidate_schema.json`), or click **Rank** to use the bundled sample. "
            "The full hybrid-retrieval + cross-encoder pipeline runs on CPU and "
            "returns a ranked top-N with fact-grounded reasoning."
        )
        with gr.Row():
            file_in = gr.File(label="candidates (.json / .jsonl)", file_types=[".json", ".jsonl"])
            top_n = gr.Slider(1, 50, value=10, step=1, label="Top-N")
        btn = gr.Button("Rank", variant="primary")
        status = gr.Textbox(label="pipeline", interactive=False)
        table = gr.Dataframe(headers=COLUMNS, label="Ranking", wrap=True)
        btn.click(_rank_upload, inputs=[file_in, top_n], outputs=[table, status])
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_demo().launch()
