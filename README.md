# redrob-hire

A recruiter-screening **Lemma pod** that turns a flood of inbound candidates into
a ranked, trustworthy shortlist — automatically. Every new candidate is scored
for **job-description fit** and screened for **fabricated / "honeypot" profiles**
by a deterministic engine; obvious fakes are **auto-rejected**, and genuine
candidates land in a **review queue ranked by fit** where a recruiter approves or
rejects them. The scoring engine is the existing **[redrob-ranker](RANKER.md)**
hybrid-retrieval pipeline (BM25 + BGE-M3 + cross-encoder + honeypot rules),
reused unchanged as a single deterministic function — **no LLM guesses the
ranking**.

Built for the **Gappy AI Hackathon** on the **Lemma** platform (lemma.work).

---

## Architecture

```mermaid
flowchart TD
  intake["Candidate intake<br/>(records.create / form / API)"] --> C[("candidates table")]
  J[("job_roles table")]

  C -- "INSERT (DATASTORE trigger)" --> W["intake-to-decision<br/>workflow"]
  W --> SA["scorer agent"]
  SA -- "tool call" --> F["score_candidate function<br/>= redrob-ranker pipeline<br/>(BM25 + BGE + cross-encoder + honeypot)"]
  SA -- "reads JD" --> J
  SA -- "writes score / breakdown / honeypot" --> C
  SA --> D{"honeypot_flag?"}
  D -- "yes" --> RJ["set_status → rejected<br/>(auto-reject)"]
  D -- "no" --> RV["set_status → in_review"]
  RV --> FG["/Recruiter approval FORM<br/>(human gate)/"]
  FG --> D2{"approved?"}
  D2 -- "yes" --> AP["set_status → approved<br/>+ decided_by / decided_at"]
  D2 -- "no" --> RJ2["set_status → rejected<br/>+ reviewer_note"]

  APP["hire-app<br/>Screen 1: Review Queue<br/>Screen 2: Candidate Detail"] -. "reads (ranked by score)" .-> C
  APP -. "Approve / Reject submits the FORM" .-> FG
```

**Pod primitives (deliberately minimal):**

| Layer | Resource | Role |
| --- | --- | --- |
| Data | `candidates` table (shared) | One row per applicant: resume, role, score, breakdown, honeypot flag/reason, status, decision. |
| Data | `job_roles` table (shared) | Open roles + the JD text scored against. |
| Automation | `score_candidate` function | **The wiring point** — wraps redrob-ranker; pure compute, no LLM. |
| Automation | `set_status` function | Coordinated status/decision write (reused by every workflow branch). |
| Automation | `scorer` agent | Picks up a candidate, calls `score_candidate`, writes the result back. |
| Automation | `intake-to-decision` workflow | INSERT trigger → score → honeypot branch → review → **human approval gate** → decision. |
| Interface | `hire-app` | 2 screens: **Review Queue** (ranked) and **Candidate Detail** (breakdown + approve/reject). |

## How redrob-ranker is reused (wrapped, not rewritten)

The hackathon-winning ranker ([RANKER.md](RANKER.md), 76/76 tests) was a *corpus*
pipeline: rank the top-100 of 100K candidates against one JD. redrob-hire needs
the opposite shape — score **one** candidate at intake — so a thin wrapper adapts
it without touching any scoring logic:

- [`src/score.py`](src/score.py) exposes **`score_candidate(resume, jd_text) -> dict`**.
  It builds a `Candidate`, then calls the *existing* `honeypot.evaluate`,
  `reranker.score_pairs`, and `scorer.score_candidate` exactly as the corpus
  pipeline does, and packages the breakdown for a Lemma row.
- The corpus-only stages (BM25 / dense retrieval *across a pool*) are skipped for
  a single candidate; the per-candidate cross-encoder, honeypot rules, and
  rule-based component scorers run unchanged. With no torch in the runtime the
  cross-encoder degrades to a neutral factor (the pipeline's documented mode), so
  honeypot + component scoring still runs — and that is the demo's hero path.
- [`redrob_ranker/`](redrob_ranker/__init__.py) is a thin installable shim
  (`pyproject.toml`) re-exporting `score_candidate`, so the Lemma function imports
  it with `from redrob_ranker import score_candidate`. **The 76-test ranker suite
  is untouched; 5 wrapper tests were added (81 total).**

The deterministic ranking happens entirely inside `score_candidate`. The `scorer`
agent only orchestrates (read row → call the tool → write the result back); it
never invents a score.

## Setup

> **Status:** the scorer, wrapper, package, seed, and every offline-checkable
> layer are verified locally (see _Verification_). The pod is **import-ready**;
> the cloud steps below require an interactive Lemma login.

```bash
# 1. Clone + install the ranker (makes `redrob_ranker` importable)
git clone https://github.com/vibhorxpandey/redrob-hire.git
cd redrob-hire
pip install -e .                 # core deps; add [ml] for the cross-encoder

# 2. Install the Lemma CLI and point it at the cloud
uv tool install lemma-terminal
lemma servers cloud --use
lemma auth login                 # interactive, browser-based

# 3. (one-time, this agent already ran it) install the builder skills
lemma skills install

# 4. Create + import the pod
lemma pods create redrob-hire
lemma pods import ./lemma         # tables -> functions -> agent -> workflow -> app
lemma pods select redrob-hire

# 5. Seed one role + five candidates (each insert runs the workflow)
bash lemma/seed/seed.sh

# 6. Open the recruiter app
lemma apps open hire-app
```

See [lemma/README.md](lemma/README.md) for the full operator runbook (grants,
the `score_candidate` package-availability note, and the end-to-end smoke test).

## Verification

Run locally, no Lemma account needed:

```bash
pip install -e .
python -m pytest -q                      # 81 passed (76 ranker + 5 wrapper)
python lemma/seed/score_preview.py       # scores the 5 seed candidates via the real pipeline
lemma workflows validate ./lemma/workflows/intake-to-decision   # graph OK
cd lemma/apps/hire-app/source && npm install && npm run build    # app builds
```

`score_preview.py` output (the exact branches the pod takes):

```
candidate            score  honeypot  outcome
------------------------------------------------------------------------
Aarav Mehta          0.790     False  -> review queue
Diya Sharma          0.752     False  -> review queue
Sneha Iyer           0.530     False  -> review queue
Rohan Gupta          0.367     False  -> review queue
Karan Malhotra       0.162      True  AUTO-REJECT
```

## Screenshots

_(Placeholders — capture after deploying with `lemma apps open hire-app`.)_

| Review Queue | Candidate Detail |
| --- | --- |
| ![Review Queue](docs/screenshots/review-queue.png) | ![Candidate Detail](docs/screenshots/candidate-detail.png) |

## Repository layout

```
src/                       redrob-ranker pipeline (UNCHANGED) + src/score.py wrapper
redrob_ranker/             installable shim -> from redrob_ranker import score_candidate
pyproject.toml             makes the ranker pip-installable (pinned; [ml] extra = torch/BGE)
tests/                     81 tests (76 ranker + 5 wrapper)
RANKER.md                  the original redrob-ranker writeup (pipeline deep-dive)
lemma/                     the redrob-hire pod bundle (import with `lemma pods import ./lemma`)
  pod.json
  tables/{candidates,job_roles}/
  functions/{score_candidate,set_status}/
  agents/scorer/
  workflows/intake-to-decision/
  apps/hire-app/source/      Vite + lemma-sdk recruiter app
  seed/                      seed.sh + records/ + score_preview.py
  README.md                  operator runbook
```

## Credits

- **Gappy AI Hackathon** — submission.
- **Lemma SDK / platform** (lemma.work) — pod orchestration, tables, agents,
  workflows, and the app surface.
- **redrob-ranker** — the underlying hybrid-retrieval scoring engine ([RANKER.md](RANKER.md)).
