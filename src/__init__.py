"""redrob-ranker: AI candidate-ranking pipeline for the Redrob hackathon.

Stages:
    1. Coarse filter   (honeypot + title gate + activity gate)
    2. Retrieval       (BM25 + bi-encoder)
    3. Cross-encoder   rerank
    4. Component shell  (rule-based weighted score)
"""

__version__ = "0.1.0"
