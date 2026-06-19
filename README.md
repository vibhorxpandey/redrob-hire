# Redrob Candidate Ranker

Ranking system for the Redrob "Intelligent Candidate Discovery & Ranking
Challenge": select the top-100 best-fit candidates from a 100K pool for a
Senior AI Engineer JD, on CPU within a 5-minute budget.

Work in progress — see `submission_spec` in the bundle for the full task.

## Layout (initial)

```
rank.py                   ranking entrypoint (-> submission.csv)
precompute_embeddings.py  offline embedding precompute
src/                      pipeline modules
data/                     hand-engineered config (skills, titles, queries)
tests/                    pytest suite
bundle/                   provided hackathon inputs + validator
```

## Setup

```bash
pip install -r requirements.txt
python -m pytest -q
```
