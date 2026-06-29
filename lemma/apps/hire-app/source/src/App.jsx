import React, { useEffect, useState } from "react";
import { LemmaClient } from "lemma-sdk";
import {
  AuthGuard,
  useRecords,
  useWorkflowRunWaitAssignments,
  useWorkflowResume,
} from "lemma-sdk/react";

// Config (apiUrl / authUrl / podId) is injected by the host as
// window.__LEMMA_CONFIG__ when the app is served, so no constructor args.
const client = new LemmaClient();

export default function App() {
  return (
    <AuthGuard client={client}>
      <Shell />
    </AuthGuard>
  );
}

function Shell() {
  const [selected, setSelected] = useState(null);
  return (
    <div className="app">
      <header className="topbar">
        <span className="brand">redrob<b>hire</b></span>
        <span className="sub">Recruiter review queue · JD-fit + honeypot screening</span>
      </header>
      {selected ? (
        <CandidateDetail candidate={selected} onBack={() => setSelected(null)} />
      ) : (
        <ReviewQueue onOpen={setSelected} />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Screen 1 — Review Queue: candidates awaiting a human decision, ranked by fit.
// ---------------------------------------------------------------------------
function ReviewQueue({ onOpen }) {
  const { records, isLoading, error, refresh } = useRecords({
    client,
    tableName: "candidates",
    filters: [{ field: "status", op: "eq", value: "in_review" }],
    sort: [{ field: "score", direction: "desc" }],
    limit: 100,
  });

  return (
    <main className="screen">
      <div className="screen-head">
        <h1>Review queue</h1>
        <button className="ghost" onClick={() => refresh()}>Refresh</button>
      </div>
      {isLoading && <div className="muted">Loading candidates…</div>}
      {error && <div className="error">Failed to load: {error.message}</div>}
      {!isLoading && !error && records.length === 0 && (
        <div className="empty">
          No candidates in review. New candidates are scored automatically; honeypots are
          auto-rejected, genuine candidates land here ranked by fit.
        </div>
      )}
      {records.length > 0 && (
        <table className="queue">
          <thead>
            <tr>
              <th>Candidate</th>
              <th>Role</th>
              <th className="num">Fit score</th>
              <th>Honeypot</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {records.map((c) => (
              <tr key={c.id}>
                <td className="strong">{c.name}</td>
                <td className="muted">{c.role_applied}</td>
                <td className="num mono">{fmtScore(c.score)}</td>
                <td>
                  <span className={c.honeypot_flag ? "badge bad" : "badge ok"}>
                    {c.honeypot_flag ? "FLAGGED" : "clear"}
                  </span>
                </td>
                <td className="right">
                  <button className="primary" onClick={() => onOpen(c)}>Review</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </main>
  );
}

// ---------------------------------------------------------------------------
// Screen 2 — Candidate Detail: full row + score breakdown + approve / reject.
// Approve/Reject submits the workflow's human-approval FORM gate.
// ---------------------------------------------------------------------------
function CandidateDetail({ candidate, onBack }) {
  const { assignments, isLoading: waitsLoading } = useWorkflowRunWaitAssignments({ client });
  const { resume, isResuming, error: resumeError } = useWorkflowResume({ client });
  const [wait, setWait] = useState(null); // { runId, nodeId }
  const [note, setNote] = useState("");
  const [msg, setMsg] = useState(null);

  // Match this candidate to the workflow run parked on its approval FORM.
  // The DATASTORE trigger puts the candidate's row id at
  // execution_context.start.metadata.record_id (see workflows reference).
  useEffect(() => {
    let cancelled = false;
    (async () => {
      for (const a of assignments || []) {
        try {
          const run = await client.workflows.get(a.run.id);
          const rid = run?.execution_context?.start?.metadata?.record_id;
          if (rid === candidate.id) {
            if (!cancelled) setWait({ runId: a.run.id, nodeId: a.wait.node_id });
            return;
          }
        } catch {
          /* skip runs we can't read */
        }
      }
    })();
    return () => { cancelled = true; };
  }, [assignments, candidate.id]);

  async function decide(approved) {
    if (!wait) {
      setMsg("No pending approval form is parked for this candidate yet — try Refresh in a moment.");
      return;
    }
    try {
      await resume({ approved, reviewer_note: note, candidate_id: candidate.id }, wait);
      onBack();
    } catch (e) {
      setMsg(e?.message || "Failed to submit decision.");
    }
  }

  const bd = candidate.score_breakdown || {};
  return (
    <main className="screen detail">
      <button className="ghost back" onClick={onBack}>← Back to queue</button>
      <div className="card head-card">
        <div>
          <h1>{candidate.name}</h1>
          <div className="muted">{candidate.role_applied}{candidate.email ? ` · ${candidate.email}` : ""}{candidate.source ? ` · via ${candidate.source}` : ""}</div>
        </div>
        <div className="scorebox">
          <div className="score">{fmtScore(candidate.score)}</div>
          <div className="muted small">fit score</div>
        </div>
      </div>

      {candidate.honeypot_flag && (
        <div className="card warn">
          <strong>Honeypot flagged.</strong> {candidate.honeypot_reason}
        </div>
      )}

      <div className="card">
        <h2>Score breakdown</h2>
        <div className="bars">
          <Bar label="Title fit" v={bd.title_fit} extra={bd.title_tier ? `tier ${bd.title_tier}` : ""} />
          <Bar label="Skills" v={bd.skills} />
          <Bar label="Career" v={bd.career} />
          <Bar label="Behavioral" v={bd.behavioral} />
          <Bar label="Experience" v={bd.experience} />
          <Bar label="Location" v={bd.location} />
          <Bar label="Education" v={bd.education} />
          <Bar label="Cross-encoder" v={bd.cross_enc_norm} extra={bd.cross_encoder_used ? "" : "neutral (no ML backend)"} />
        </div>
        <details>
          <summary>Raw breakdown JSON</summary>
          <pre className="json">{JSON.stringify(candidate.score_breakdown, null, 2)}</pre>
        </details>
      </div>

      <div className="card">
        <h2>Resume</h2>
        <pre className="resume">{candidate.resume_text}</pre>
      </div>

      <div className="card decide">
        <h2>Decision</h2>
        <textarea
          placeholder="Reviewer note (optional)"
          value={note}
          onChange={(e) => setNote(e.target.value)}
        />
        <div className="row">
          <button className="approve" disabled={isResuming} onClick={() => decide(true)}>
            {isResuming ? "Submitting…" : "Approve"}
          </button>
          <button className="reject" disabled={isResuming} onClick={() => decide(false)}>
            Reject
          </button>
        </div>
        {waitsLoading && <div className="muted small">Locating approval task…</div>}
        {!waitsLoading && !wait && <div className="muted small">Approval task not located yet.</div>}
        {(msg || resumeError) && <div className="error small">{msg || resumeError.message}</div>}
      </div>
    </main>
  );
}

function Bar({ label, v, extra }) {
  const pct = Math.max(0, Math.min(1, Number(v) || 0)) * 100;
  return (
    <div className="bar-row">
      <span className="bar-label">{label}</span>
      <span className="bar-track"><span className="bar-fill" style={{ width: `${pct}%` }} /></span>
      <span className="bar-val mono">{v == null ? "—" : Number(v).toFixed(2)}</span>
      {extra ? <span className="bar-extra muted small">{extra}</span> : null}
    </div>
  );
}

function fmtScore(s) {
  return s == null ? "—" : Number(s).toFixed(3);
}
