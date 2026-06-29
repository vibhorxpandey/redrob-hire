# Redrob Candidate Ranker

A CPU-only system that ranks the **top 100 best-fit candidates** out of a
100,000-candidate pool for the Redrob *Senior AI Engineer* job description. It
runs end-to-end in **~3–4 minutes** on an 8-core laptop (well inside the 5-minute
budget), keeps the planted honeypots to **1.0%** of the top 100 (disqualification
threshold is 10%), and ships with **76/76 passing tests**. No LLM is called at
rank time.

## Approach

Hybrid retrieval → cross-encoder rerank → rule-weighted component scoring.

I chose this over an end-to-end LLM ranker for three reasons: it fits a 5-minute
CPU budget where a per-candidate LLM call never could; every score is
**interpretable** (you can read exactly why a candidate ranked where they did);
and the dataset's keyword-stuffer traps are precisely the failure mode a pure
embedding/LLM ranker falls for — a "Marketing Manager" with a stuffed AI skill
list looks great to an embedder, so title and skill *trust* have to be explicit,
rule-based gates rather than learned features.

## Pipeline

```
100,000 candidates
    │  honeypot structural rules + Tier-D title gate + activity filter
    ▼
29,380 survivors
    │  BM25  ⊕  bi-encoder (BAAI/bge-small-en-v1.5, precomputed) fusion
    ▼
top 250
    │  cross-encoder rerank (BAAI/bge-reranker-base, distilled JD)
    ▼
top 100  →  component-shell rescore (× honeypot multiplier)  →  submission.csv
```

`final = base × honeypot_multiplier × (0.4 + 0.6·cross_enc_norm)`, where `base`
is a weighted sum of seven rule-based components (title, trust-weighted skills,
career trajectory, geometric-mean behavioral composite, experience, location,
education).

## Reproduce

### Prerequisites
Python 3.11+, 16 GB RAM, CPU only. No GPU, no network at rank-time. (Built and
validated on Python 3.14 with `torch==2.11` CPU wheels; use 3.10–3.12 if your
interpreter lacks a torch wheel.)

### One-time precompute (offline, ~30 min)
```bash
pip install -r requirements.txt
python precompute_embeddings.py --candidates bundle/candidates.jsonl --out artifacts/
```

**Note on artifacts.** `artifacts/` is gitignored. The 153 MB candidate
embeddings are deterministic from `candidates.jsonl` and the seeded
BGE-small-en-v1.5 model, so running `precompute_embeddings.py` once reproduces
them (~30 min on an 8-core CPU). The Stage-3 grading environment is expected to
run this step once before invoking `rank.py`.

### Produce the submission (< 5 min on CPU)
```bash
python rank.py --candidates bundle/candidates.jsonl \
    --jd bundle/job_description.md \
    --artifacts artifacts/ \
    --out submission.csv
```

### Validate the format
```bash
python bundle/validate_submission.py submission.csv
```

> The pipeline degrades gracefully: if the ML backends or precomputed artifacts
> are missing it falls back to BM25-only retrieval with a neutral cross-encoder
> factor and still produces a valid, deterministic ranking.

## Results

- **Runtime:** ~3–4 min on 8-core CPU (observed range across runs: 194s–289s on
  a Windows laptop under typical load; dedicated container compute expected to
  land near the lower bound). Well within the 5-min budget.
- **Format:** valid — 100 rows, ranks 1–100 unique, scores monotonically non-increasing
- **Honeypot rate in top 100:** 1.0% (disqualification threshold: 10%)
- **Tests:** 76/76 passing (`python -m pytest -q`)
- **Determinism:** same input → same output; tie-break by `candidate_id` ascending

## Design decisions

- **Title is a hard gate, not a feature.** D-tier titles (Marketing/HR Manager,
  Business/Financial Analyst, …) get `title_fit = 0` and are dropped at Stage 1,
  no matter how many AI keywords sit in their skill list. This is the primary
  defense against the dataset's keyword-stuffer traps.
- **Skills get a trust multiplier.** `trust = min(1, endorsements/10) ·
  min(1, duration_months/24)`, so a freshly-added, unendorsed "expert" skill
  contributes ~0. Lazy stuffing earns nothing; off-target CV/speech/robotics
  skills subtract.
- **Behavioral signals use a geometric mean.** Seven activity signals
  (recency, response rate, completeness, …) are multiplied and rooted, so a
  single dead signal — e.g. inactive for 6 months — pulls the composite down
  hard, matching the JD's "for hiring purposes, not actually available" note.
- **The cross-encoder is fed a distilled JD.** `bge-reranker-base` only sees
  ~512 tokens, and the raw 2,500-word JD's first 512 tokens are narrative
  preamble. Feeding the raw JD let a "Business Analyst" with zero IR skills score
  the single highest relevance (ce = 1.00); a curated 263-token requirements
  summary fixed it (see commit `fix(reranker): distill JD + tighten Tier-D`).

## What I'd do with more time

- A/B the cross-encoder against **ColBERT-v2** late-interaction retrieval for
  top-k precision.
- **Distil the cross-encoder** into a small LightGBM ranker on weak labels to
  cut Stage-3 latency and lift the survivor budget back to 500+.
- Build a **synthetic, LLM-generated offline eval set** (before submission, no
  rank-time LLM) to tune the component weights against held-out relevance labels
  instead of hand-picked coefficients.
- Stronger honeypot detection using **company-founding-date lookups** to catch
  "8 years at a 3-year-old company" directly rather than via tenure heuristics.

## Repository structure

```
rank.py                    one-command entrypoint  (-> submission.csv)
precompute_embeddings.py   offline candidate + JD embedding precompute
src/
  io.py        pydantic schema + streaming loader (nested -> flat)
  honeypot.py  6 structural honeypot rules + stepwise multiplier
  title.py     4-tier title classifier (Tier-D = trap kill)
  skills.py    JD skill banks + endorsement/duration trust multiplier
  career.py  behavioral.py  location.py  education.py   component scorers
  lexical.py   BM25     dense.py  bi-encoder    reranker.py  cross-encoder
  scorer.py    Stage-4 component combiner
  reasoning.py rank-band-aware, fact-grounded reasoning
  pipeline.py  Stage 1-4 orchestration
data/          JD queries + skill/title/city/consulting config (YAML)
tests/         pytest suite (76 tests)
sandbox/       Gradio app for the sandbox demo (runs in a Colab notebook)
bundle/        provided hackathon inputs + the official validator
artifacts/     precomputed embeddings (gitignored; produced by precompute)
```

## AI tool usage

Claude (architecture discussion, code review) and Claude Code (incremental
scaffolding under direction). No candidate data was sent to any LLM. No
hosted-LLM calls during ranking. All scoring logic, weights, the JD query bank,
the skills bank, and the honeypot rules were hand-engineered.
