"""Generate a deterministic synthetic ``tests/fixtures/synthetic_sample.json``
with KNOWN labels (clear winners, keyword-stuffers, honeypots) so the unit
tests can assert on specific candidate ids. Distinct from the real, unlabeled
``bundle/sample_candidates.json`` used for end-to-end runs.

Produces a mix that exercises every pipeline branch:
  - strong Tier-A AI/IR engineers (clear winners)
  - Tier-B SWE/DS with ML evidence
  - Tier-C data/cloud engineers
  - Tier-D keyword stuffers (must score ~0 on title_fit)
  - consulting-only careers (career_trajectory penalty)
  - abroad candidates (location penalty)
  - several deliberate honeypots (each tripping specific structural rules)

Run:  python tools/make_sample.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "synthetic_sample.json"

RNG = random.Random(42)
TODAY = "2026-06-19"


def _skill(name: str, prof: str, endorse: int, months: int) -> dict:
    return {
        "name": name,
        "proficiency": prof,
        "endorsements": endorse,
        "duration_months": months,
    }


def _career(title: str, company: str, desc: str, months: int, start: str) -> dict:
    return {
        "title": title,
        "company": company,
        "description": desc,
        "duration_months": months,
        "start_date": start,
    }


def _edu(inst: str, tier: str, sy: int, ey: int) -> dict:
    return {"institution": inst, "tier": tier, "start_year": sy, "end_year": ey}


def base(cid: str, **kw) -> dict:
    rec = {
        "candidate_id": cid,
        "headline": "",
        "summary": "",
        "location": "Pune, India",
        "years_of_experience": 6,
        "last_active_date": "2026-06-01",
        "recruiter_response_rate": 0.6,
        "profile_completeness_score": 85,
        "open_to_work_flag": True,
        "willing_to_relocate": True,
        "notice_period_days": 30,
        "github_activity_score": 60,
        "interview_completion_rate": 0.7,
        "applications_submitted_30d": 5,
        "profile_views_received_30d": 20,
        "career_history": [],
        "skills": [],
        "education": [],
    }
    rec.update(kw)
    return rec


def build() -> list[dict]:
    out: list[dict] = []

    # --- 5 strong Tier-A AI / IR engineers (the intended winners) ---
    strong_specs = [
        ("Pune", "tier_1", "Razorpay"),
        ("Noida", "tier_1", "Sprinklr"),
        ("Bangalore", "tier_2", "Flipkart"),
        ("Hyderabad", "tier_1", "Microsoft"),
        ("Pune", "tier_2", "Wayfair"),
    ]
    for i, (city, etier, comp) in enumerate(strong_specs, start=1):
        out.append(
            base(
                f"AI{i:03d}",
                headline="Senior AI Engineer building production search & retrieval",
                summary=(
                    "Senior AI Engineer specializing in information retrieval, "
                    "semantic search and learning-to-rank. Built RAG pipelines, "
                    "hybrid BM25 + dense retrieval with FAISS, and cross-encoder "
                    "reranking serving low-latency relevance at scale."
                ),
                location=f"{city}, India",
                years_of_experience=6 + i % 3,
                career_history=[
                    _career(
                        "Senior ML Engineer",
                        comp,
                        "Owned ranking and retrieval: embeddings, FAISS vector "
                        "search, learning-to-rank, NDCG/MRR evaluation, RAG with LLMs.",
                        36,
                        "2023-01-01",
                    ),
                    _career(
                        "ML Engineer",
                        "Freshworks",
                        "Built recommendation systems and semantic search with "
                        "sentence-transformers and Elasticsearch; A/B tested ranking.",
                        30,
                        "2020-06-01",
                    ),
                ],
                skills=[
                    _skill("Embeddings", "expert", 25, 40),
                    _skill("FAISS", "advanced", 15, 30),
                    _skill("Information Retrieval", "expert", 20, 36),
                    _skill("RAG", "advanced", 12, 24),
                    _skill("Learning-to-Rank", "advanced", 11, 28),
                    _skill("Python", "expert", 40, 60),
                    _skill("PyTorch", "advanced", 18, 36),
                ],
                education=[_edu("IIT Bombay", etier, 2014, 2018)],
            )
        )

    # --- 4 Tier-B SWE / Data Scientist WITH ML evidence ---
    for i in range(1, 5):
        out.append(
            base(
                f"SWE{i:03d}",
                headline="Senior Software Engineer",
                summary="Backend engineer who pivoted into ML and search relevance.",
                location="Bangalore, India",
                years_of_experience=5 + i,
                career_history=[
                    _career(
                        "Software Engineer",
                        "Zomato",
                        "Worked on search ranking and retrieval features; built "
                        "embeddings-based recommendation and A/B tested relevance.",
                        40,
                        "2021-03-01",
                    )
                ],
                skills=[
                    _skill("Python", "expert", 30, 50),
                    _skill("Elasticsearch", "advanced", 9, 24),
                    _skill("Vector Search", "intermediate", 6, 14),
                    _skill("XGBoost", "advanced", 8, 20),
                ],
                education=[_edu("BITS Pilani", "tier_2", 2013, 2017)],
            )
        )

    # --- 3 Tier-C data / cloud / mlops engineers (thin ML) ---
    for i in range(1, 4):
        out.append(
            base(
                f"DE{i:03d}",
                headline="Data Engineer",
                summary="Data pipelines and infrastructure; some ML adjacency.",
                location="Chennai, India",
                career_history=[
                    _career(
                        "Data Engineer",
                        "Cloudera",
                        "Built ETL pipelines, Spark jobs, and feature stores.",
                        36,
                        "2022-01-01",
                    )
                ],
                skills=[
                    _skill("Python", "advanced", 12, 30),
                    _skill("Feature Engineering", "intermediate", 5, 12),
                ],
                education=[_edu("VIT", "tier_3", 2014, 2018)],
            )
        )

    # --- 4 Tier-D keyword stuffers (must be killed on title_fit) ---
    d_titles = [
        ("Marketing Manager", "GrowthCo"),
        ("Mechanical Engineer", "Tata Motors"),
        ("Graphic Designer", "PixelWorks"),
        ("QA Engineer", "TestLabs"),
    ]
    for i, (title, comp) in enumerate(d_titles, start=1):
        out.append(
            base(
                f"D{i:03d}",
                headline=title,
                summary=(
                    "AI machine learning deep learning NLP RAG embeddings FAISS "
                    "vector search transformers LLM information retrieval ranking "  # stuffing
                ),
                career_history=[_career(title, comp, "General duties.", 48, "2021-01-01")],
                skills=[
                    _skill("Embeddings", "expert", 1, 2),
                    _skill("FAISS", "expert", 0, 1),
                    _skill("RAG", "advanced", 1, 2),
                    _skill("Information Retrieval", "advanced", 0, 1),
                ],
                education=[_edu("Local College", "tier_4", 2012, 2016)],
            )
        )

    # --- 2 consulting-only careers (career_trajectory -0.4) ---
    for i, comp in enumerate(["Infosys", "TCS"], start=1):
        out.append(
            base(
                f"CON{i:03d}",
                headline="Software Engineer",
                summary="Worked across client projects in services.",
                career_history=[
                    _career("Software Engineer", comp, "Java/.NET delivery for clients.", 60, "2019-01-01"),
                    _career("Systems Engineer", comp, "Support and maintenance.", 24, "2017-01-01"),
                ],
                skills=[_skill("Python", "intermediate", 6, 20), _skill("Java", "advanced", 10, 40)],
                education=[_edu("Anna University", "tier_3", 2012, 2016)],
            )
        )

    # --- 2 abroad strong candidates (location penalty) ---
    for i, city in enumerate(["London, UK", "Berlin, Germany"], start=1):
        out.append(
            base(
                f"ABR{i:03d}",
                headline="Machine Learning Engineer",
                summary="Search and retrieval engineer with RAG and embeddings.",
                location=city,
                willing_to_relocate=False,
                career_history=[
                    _career("ML Engineer", "Spotify", "Recommendation and retrieval; embeddings, FAISS.", 36, "2022-01-01")
                ],
                skills=[
                    _skill("Embeddings", "expert", 20, 36),
                    _skill("RAG", "advanced", 10, 20),
                    _skill("Python", "expert", 30, 48),
                ],
                education=[_edu("ETH Zurich", "tier_1", 2013, 2017)],
            )
        )

    # --- 6 deliberate honeypots, each tripping a specific rule ---
    # H1: rule 1 — career months >> 12*yoe + 12
    out.append(
        base(
            "HP1",
            headline="AI Engineer",
            summary="Embeddings RAG FAISS retrieval ranking.",
            years_of_experience=2,
            career_history=[_career("ML Engineer", "Acme", "ranking retrieval embeddings RAG", 200, "2010-01-01")],
            skills=[_skill("Embeddings", "expert", 15, 36)],
        )
    )
    # H2: rule 2 — >=4 expert/advanced skills with duration <=3
    out.append(
        base(
            "HP2",
            headline="AI Engineer",
            summary="Information retrieval embeddings FAISS RAG ranking search.",
            career_history=[_career("ML Engineer", "Acme", "retrieval ranking embeddings", 30, "2023-01-01")],
            skills=[
                _skill("Embeddings", "expert", 20, 2),
                _skill("FAISS", "advanced", 18, 1),
                _skill("RAG", "expert", 22, 3),
                _skill("Information Retrieval", "advanced", 19, 2),
                _skill("Vector Search", "expert", 17, 1),
            ],
        )
    )
    # H3: rule 3 — >=10 skills AND median endorsements < 3
    out.append(
        base(
            "HP3",
            headline="AI Engineer",
            summary="retrieval ranking embeddings RAG search relevance",
            career_history=[_career("ML Engineer", "Acme", "retrieval ranking embeddings RAG", 36, "2022-01-01")],
            skills=[_skill(f"Skill{j}", "advanced", 1, 24) for j in range(12)],
        )
    )
    # H4: rule 4 — yoe>0 but no career entry with duration>0
    out.append(
        base(
            "HP4",
            headline="AI Engineer",
            summary="embeddings retrieval ranking RAG",
            years_of_experience=5,
            career_history=[_career("ML Engineer", "Acme", "retrieval ranking", 0, "2022-01-01")],
            skills=[_skill("Embeddings", "expert", 12, 30)],
        )
    )
    # H5: rule 5 — education end_year > start_year + 8
    out.append(
        base(
            "HP5",
            headline="AI Engineer",
            summary="embeddings retrieval ranking RAG FAISS",
            career_history=[_career("ML Engineer", "Acme", "retrieval ranking embeddings", 36, "2022-01-01")],
            skills=[_skill("Embeddings", "advanced", 10, 30)],
            education=[_edu("Some University", "tier_2", 2008, 2020)],
        )
    )
    # H6: rule 6 — response>0.9 but 0 apps & 0 profile views
    out.append(
        base(
            "HP6",
            headline="AI Engineer",
            summary="embeddings retrieval ranking RAG",
            recruiter_response_rate=0.95,
            applications_submitted_30d=0,
            profile_views_received_30d=0,
            career_history=[_career("ML Engineer", "Acme", "retrieval ranking embeddings", 36, "2022-01-01")],
            skills=[_skill("Embeddings", "advanced", 10, 30)],
        )
    )

    return out


def main() -> None:
    records = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)
    print(f"Wrote {len(records)} synthetic candidates -> {OUT}")


if __name__ == "__main__":
    main()
