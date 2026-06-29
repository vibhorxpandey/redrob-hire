#input_type_name: ScoreCandidateInput
#output_type_name: ScoreCandidateResult
#function_name: score_candidate
#python_packages: redrob-ranker

# Deterministic JD-fit + honeypot scoring for ONE candidate.
#
# This is the wiring point between the Lemma pod and the existing redrob-ranker
# pipeline (BM25 + BGE-M3 + cross-encoder reranker + honeypot). It is a THIN
# wrapper — all scoring logic lives unchanged in the `redrob_ranker` package
# (declared above via #python_packages). No LLM judgment happens here; the score
# is fully deterministic and reproducible.
#
# In a lightweight runtime without torch (the Lemma function sandbox), the
# cross-encoder degrades to a neutral factor and the honeypot + rule-based
# component scoring still runs — exactly the pipeline's documented degraded mode.

from typing import Any

from lemma_sdk import FunctionContext
from pydantic import BaseModel, Field

from redrob_ranker import score_candidate as _rank_score


class ScoreCandidateInput(BaseModel):
    resume_text: str
    jd_text: str = ""


class ScoreCandidateResult(BaseModel):
    candidate_id: str
    score: float
    score_breakdown: dict[str, Any] = Field(default_factory=dict)
    honeypot_flag: bool = False
    honeypot_reason: str = ""
    reasoning: str = ""


def score_candidate(ctx: FunctionContext, data: ScoreCandidateInput) -> ScoreCandidateResult:
    result = _rank_score(data.resume_text, data.jd_text)
    return ScoreCandidateResult(
        candidate_id=result["candidate_id"],
        score=float(result["score"]),
        score_breakdown=result["score_breakdown"],
        honeypot_flag=bool(result["honeypot_flag"]),
        honeypot_reason=result["honeypot_reason"],
        reasoning=result.get("reasoning", ""),
    )
