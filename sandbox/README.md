---
title: Redrob Ranker
emoji: 🎯
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
python_version: "3.11"
pinned: false
---

# Redrob Candidate Ranker — Sandbox

A CPU-only demo of a hybrid candidate-ranking system built for the Redrob "Intelligent Candidate Discovery & Ranking Challenge". It scores candidates against a Senior AI Engineer job description using honeypot/title gating, BM25 + bi-encoder retrieval, a `bge-reranker-base` cross-encoder, and a rule-weighted component shell — then emits a fact-grounded reason for each rank. No LLM is called at rank time.

Source code and full methodology: **https://github.com/vibhorxpandey/redrob-ranker**

## Usage

Upload a JSONL file (or a JSON array) of up to 100 candidate records — the schema is in `candidate_schema.json` in the GitHub repo — then click **Rank** to get a ranked top-N with reasoning. Click **Rank** with no file to score the bundled 50-candidate sample.

Candidate embeddings are computed on the fly, so the demo does not ship the full 100K embedding index; only the small JD query-embedding file is pre-baked.
