#!/usr/bin/env python
"""Generate seed record payloads for the redrob-hire pod.

Writes one job_roles payload and five candidates payloads into seed/records/.
`resume_text` holds a STRUCTURED candidate JSON record (the redrob_ranker
wrapper accepts JSON-in-resume_text), so the deterministic honeypot rules and
rule-based component scorers fire — not just the cross-encoder.

The five candidates exercise every branch of the workflow:
  - two strong matches  -> high score, no honeypot      -> review queue (top)
  - one weak match      -> low score, no honeypot        -> review queue (bottom)
  - one borderline      -> mid score, no honeypot        -> review queue (middle)
  - one honeypot        -> trips >=2 structural rules     -> AUTO-REJECTED

Run once (no Lemma needed); the JSON files are committed so seed.sh just imports
them. Regenerate with:  python seed/build_seed.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "records"
OUT.mkdir(parents=True, exist_ok=True)

ROLE_TITLE = "Senior AI Engineer"

JD_TEXT = (
    "Senior AI Engineer — Search & Retrieval. You will own production information "
    "retrieval and ranking: hybrid BM25 + dense (bi-encoder) retrieval, cross-encoder "
    "reranking, RAG pipelines, and learning-to-rank, with rigorous offline evaluation "
    "(NDCG, MRR, MAP) and low-latency serving. Strong Python, embeddings, vector search "
    "(FAISS), and 5-9 years building ML systems in production. Bonus: semantic search, "
    "recommendation systems, and LLM application experience."
)

MUST_HAVES = [
    "5+ years production ML/AI engineering",
    "Information retrieval / ranking (BM25, dense, cross-encoder)",
    "Embeddings + vector search (FAISS)",
    "Strong Python",
]


def cand_record(**kw):
    """Build a structured candidate record (the redrob_ranker schema)."""
    base = {
        "location": "Bengaluru, India",
        "last_active_date": "2026-06-20",
        "recruiter_response_rate": 0.6,
        "profile_completeness_score": 85,
        "open_to_work_flag": True,
        "willing_to_relocate": True,
        "notice_period_days": 30,
        "github_activity_score": 60,
        "interview_completion_rate": 0.7,
        "applications_submitted_30d": 5,
        "profile_views_received_30d": 20,
        "education": [],
    }
    base.update(kw)
    return base


# --- 1. STRONG: genuine Senior AI / IR engineer -----------------------------
strong1 = cand_record(
    headline="Senior AI Engineer — production search & retrieval",
    current_title="Senior ML Engineer",
    summary="Senior AI Engineer specializing in information retrieval, semantic search and "
    "learning-to-rank. Built RAG pipelines, hybrid BM25 + dense retrieval with FAISS, and "
    "cross-encoder reranking serving low-latency relevance at scale.",
    years_of_experience=7,
    career_history=[
        {"title": "Senior ML Engineer", "company": "Razorpay",
         "description": "Owned ranking and retrieval: embeddings, FAISS vector search, "
                        "learning-to-rank, NDCG/MRR evaluation, RAG with LLMs.",
         "duration_months": 36, "start_date": "2023-01-01", "is_current": True},
        {"title": "ML Engineer", "company": "Freshworks",
         "description": "Built recommendation systems and semantic search with "
                        "sentence-transformers and Elasticsearch; A/B tested ranking.",
         "duration_months": 30, "start_date": "2020-06-01"},
    ],
    skills=[
        {"name": "Information Retrieval", "proficiency": "expert", "endorsements": 20, "duration_months": 36},
        {"name": "Embeddings", "proficiency": "expert", "endorsements": 25, "duration_months": 40},
        {"name": "FAISS", "proficiency": "advanced", "endorsements": 15, "duration_months": 30},
        {"name": "RAG", "proficiency": "advanced", "endorsements": 12, "duration_months": 24},
        {"name": "Learning-to-Rank", "proficiency": "advanced", "endorsements": 11, "duration_months": 28},
        {"name": "Python", "proficiency": "expert", "endorsements": 40, "duration_months": 60},
    ],
    education=[{"institution": "IIT Bombay", "tier": "tier_1", "start_year": 2014, "end_year": 2018}],
)

# --- 2. STRONG: genuine senior, big-tech ------------------------------------
strong2 = cand_record(
    headline="AI Engineer — recommendation & retrieval",
    current_title="Senior Machine Learning Engineer",
    summary="ML engineer building large-scale recommendation and retrieval systems: "
    "embeddings, FAISS, RAG, cross-encoder reranking, and relevance evaluation.",
    years_of_experience=8,
    location="Hyderabad, India",
    career_history=[
        {"title": "Senior ML Engineer", "company": "Microsoft",
         "description": "Retrieval and ranking: dense embeddings, vector search, "
                        "learning-to-rank, RAG with LLMs, NDCG evaluation.",
         "duration_months": 40, "start_date": "2022-09-01", "is_current": True},
        {"title": "ML Engineer", "company": "Flipkart",
         "description": "Search relevance, recommendation systems, A/B testing.",
         "duration_months": 32, "start_date": "2019-01-01"},
    ],
    skills=[
        {"name": "Embeddings", "proficiency": "expert", "endorsements": 30, "duration_months": 48},
        {"name": "Information Retrieval", "proficiency": "advanced", "endorsements": 18, "duration_months": 36},
        {"name": "RAG", "proficiency": "advanced", "endorsements": 14, "duration_months": 22},
        {"name": "Vector Search", "proficiency": "advanced", "endorsements": 16, "duration_months": 30},
        {"name": "Python", "proficiency": "expert", "endorsements": 45, "duration_months": 72},
    ],
    education=[{"institution": "IIT Delhi", "tier": "tier_1", "start_year": 2012, "end_year": 2016}],
)

# --- 3. WEAK: data engineer, only adjacent to the role ----------------------
weak = cand_record(
    headline="Data Engineer",
    current_title="Data Engineer",
    summary="Data pipelines and infrastructure; some ML adjacency.",
    location="Chennai, India",
    years_of_experience=6,
    career_history=[
        {"title": "Data Engineer", "company": "Cloudera",
         "description": "Built ETL pipelines, Spark jobs, and feature stores.",
         "duration_months": 48, "start_date": "2022-01-01", "is_current": True},
    ],
    skills=[
        {"name": "Python", "proficiency": "advanced", "endorsements": 12, "duration_months": 30},
        {"name": "Spark", "proficiency": "advanced", "endorsements": 10, "duration_months": 36},
        {"name": "Feature Engineering", "proficiency": "intermediate", "endorsements": 5, "duration_months": 12},
    ],
    education=[{"institution": "VIT", "tier": "tier_3", "start_year": 2014, "end_year": 2018}],
)

# --- 4. BORDERLINE: software engineer pivoting into ML/search ---------------
borderline = cand_record(
    headline="Senior Software Engineer",
    current_title="Software Engineer",
    summary="Backend engineer who pivoted into ML and search relevance.",
    years_of_experience=6,
    career_history=[
        {"title": "Software Engineer", "company": "Zomato",
         "description": "Worked on search ranking and retrieval features; built "
                        "embeddings-based recommendation and A/B tested relevance.",
         "duration_months": 40, "start_date": "2021-03-01", "is_current": True},
    ],
    skills=[
        {"name": "Python", "proficiency": "expert", "endorsements": 30, "duration_months": 50},
        {"name": "Elasticsearch", "proficiency": "advanced", "endorsements": 9, "duration_months": 24},
        {"name": "Vector Search", "proficiency": "intermediate", "endorsements": 6, "duration_months": 14},
        {"name": "XGBoost", "proficiency": "advanced", "endorsements": 8, "duration_months": 20},
    ],
    education=[{"institution": "BITS Pilani", "tier": "tier_2", "start_year": 2013, "end_year": 2017}],
)

# --- 5. HONEYPOT: fabricated profile, trips >=2 structural rules ------------
#   rule2 (>=4 strong skills held <=3 months), rule4 (no real tenure recorded),
#   rule5 (education span > 8 years)  ->  honeypot_flag = True  ->  auto-reject.
honeypot = cand_record(
    headline="AI Engineer",
    current_title="Senior AI Engineer",
    summary="embeddings retrieval ranking RAG FAISS vector search transformers LLM NLP "
    "deep learning information retrieval semantic search learning-to-rank relevance",
    years_of_experience=2,
    career_history=[
        {"title": "Senior ML Engineer", "company": "Acme AI",
         "description": "ranking retrieval embeddings RAG", "duration_months": 0,
         "start_date": "2024-01-01", "is_current": True},
    ],
    skills=[
        {"name": "Embeddings", "proficiency": "expert", "endorsements": 1, "duration_months": 2},
        {"name": "FAISS", "proficiency": "expert", "endorsements": 0, "duration_months": 1},
        {"name": "RAG", "proficiency": "expert", "endorsements": 1, "duration_months": 2},
        {"name": "Vector Search", "proficiency": "advanced", "endorsements": 0, "duration_months": 1},
    ],
    education=[{"institution": "Online University", "tier": "tier_3", "start_year": 2008, "end_year": 2020}],
)


CANDS = [
    ("cand_1_strong_aarav.json", "Aarav Mehta", "aarav.mehta@example.com", "LinkedIn", strong1),
    ("cand_2_strong_diya.json", "Diya Sharma", "diya.sharma@example.com", "Referral", strong2),
    ("cand_3_weak_rohan.json", "Rohan Gupta", "rohan.gupta@example.com", "Job board", weak),
    ("cand_4_borderline_sneha.json", "Sneha Iyer", "sneha.iyer@example.com", "LinkedIn", borderline),
    ("cand_5_honeypot_karan.json", "Karan Malhotra", "karan.malhotra@example.com", "Job board", honeypot),
]


def main() -> None:
    role = {"title": ROLE_TITLE, "jd_text": JD_TEXT, "must_haves": MUST_HAVES}
    (OUT / "role_senior_ai.json").write_text(json.dumps(role, indent=2), encoding="utf-8")

    for fname, name, email, source, record in CANDS:
        payload = {
            "name": name,
            "email": email,
            "role_applied": ROLE_TITLE,
            "source": source,
            # resume_text carries the structured candidate JSON (string value).
            "resume_text": json.dumps(record),
            "status": "new",
        }
        (OUT / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote 1 role + {len(CANDS)} candidate payloads to {OUT}")


if __name__ == "__main__":
    main()
