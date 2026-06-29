#input_type_name: SetStatusInput
#output_type_name: SetStatusResult
#function_name: set_status

# Coordinated status write for a candidate row: sets `status`, and optionally a
# reviewer note and a stamped decision (decided_by = the acting user, decided_at
# = now). Used by the workflow's FUNCTION nodes (auto-reject, send-to-review,
# approve, reject). A single field write would be a direct records call, but
# stamping the decision touches several fields together, so a function earns its
# place here (pod-model heuristic #6).

from datetime import datetime, timezone
from typing import Optional

from lemma_sdk import FunctionContext, Pod
from pydantic import BaseModel


class SetStatusInput(BaseModel):
    candidate_id: str
    status: str
    reviewer_note: Optional[str] = None
    stamp_decision: bool = False


class SetStatusResult(BaseModel):
    candidate_id: str
    status: str


def set_status(ctx: FunctionContext, data: SetStatusInput) -> SetStatusResult:
    pod = Pod.from_env()
    patch: dict = {"status": data.status}
    if data.reviewer_note is not None:
        patch["reviewer_note"] = data.reviewer_note
    if data.stamp_decision:
        patch["decided_by"] = ctx.user_id
        patch["decided_at"] = datetime.now(timezone.utc).isoformat()
    pod.table("candidates").update(data.candidate_id, patch)
    return SetStatusResult(candidate_id=data.candidate_id, status=data.status)
