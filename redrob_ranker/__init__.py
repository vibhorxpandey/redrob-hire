"""Public package surface for the redrob-ranker scoring pipeline.

`redrob_ranker.score_candidate(resume, jd_text)` is the single-candidate wrapper
the redrob-hire Lemma `scorer` agent calls as a tool. It delegates to the
historical `src` package (BM25 + BGE-M3 + cross-encoder reranker + honeypot),
which is preserved unchanged — this shim only re-exports the entrypoint under a
clean, installable import name.
"""

from src.score import ResumeInput, score_candidate

__all__ = ["score_candidate", "ResumeInput"]
__version__ = "0.1.0"
