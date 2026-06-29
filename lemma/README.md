# redrob-hire pod — operator runbook

Import-ready Lemma bundle. Folder names equal each resource's `name`; import is
dependency-ordered (tables → functions → agent → workflow → app).

## 1. Prerequisites

```bash
pip install -e ..                 # from repo root: makes `redrob_ranker` importable
uv tool install lemma-terminal
lemma servers cloud --use
lemma auth login                  # interactive (browser)
```

## 2. Create + import

```bash
lemma pods create redrob-hire
lemma pods import ./lemma --dry-run      # validate everything first
lemma pods import ./lemma
lemma pods select redrob-hire
lemma pods doctor redrob-hire            # confirm grants/targets wiring
```

## 3. Non-bundled setup (these never travel in a bundle)

**a) The `score_candidate` function must be able to `import redrob_ranker`.**
The function declares `#python_packages: redrob-ranker`. That resolves cleanly
only if the package is reachable from the function runtime. Pick one:

- **Publish** `redrob-ranker` to PyPI (`python -m build && twine upload dist/*`)
  — then `#python_packages: redrob-ranker` installs it. Ensure the `data/*.yaml`
  config files ship with the wheel (they are loaded at runtime).
- **Run the pod on a runtime/workspace where the repo is `pip install -e .`**'d
  (the verified path — `score_preview.py` runs the exact function this way).

The honeypot rules + rule-based component scorers are pure-Python and run without
torch; the cross-encoder degrades to a neutral factor if torch is absent.

**b) Records are seeded by script, not import:**

```bash
bash lemma/seed/seed.sh            # 1 role + 5 candidates; each insert runs the workflow
```

## 4. Grants (already in the bundle, replaced on every import)

| Workload | Grants |
| --- | --- |
| `score_candidate` fn | none (pure compute) |
| `set_status` fn | `candidates`: table.read, record.read/write |
| `scorer` agent | `candidates` r/w · `job_roles` r · `score_candidate` function.read+execute |

(`score_candidate` does no table writes, so nothing is mirrored onto the agent.)

## 5. End-to-end smoke test

```bash
lemma workflows runs list intake-to-decision        # one run per seeded candidate
lemma records list candidates --limit 10
#   Karan Malhotra -> status=rejected, honeypot_flag=true   (auto-rejected)
#   Aarav / Diya / Sneha / Rohan -> status=in_review, ranked by score desc
lemma apps open hire-app
#   Review Queue -> open a candidate -> Approve  -> status=approved, decided_by/decided_at set
#                                       Reject   -> status=rejected, reviewer_note set
```

## Known verification points (test on first deploy)

- **Approval gate ↔ candidate match.** The app finds the parked approval FORM by
  matching `execution_context.start.metadata.record_id` to the candidate row id
  (see `apps/hire-app/source/src/App.jsx`). The FORM is unassigned so any pod
  member can approve; if your org scopes the "assigned-to-me" queue strictly,
  assign the FORM to a recruiter member id in
  `workflows/intake-to-decision/intake-to-decision.json`.
- **`decided_by`** is stamped from the acting (run-owner) identity in `set_status`.
- **Honeypot threshold** = 2+ structural rules (`HONEYPOT_REJECT_MIN_FLAGS` in
  `src/score.py`); tune there if you want stricter/looser auto-reject.
