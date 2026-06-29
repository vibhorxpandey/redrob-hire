#!/usr/bin/env python
"""Preview how the seed candidates score locally, using the SAME function the
Lemma pod calls (redrob_ranker.score_candidate). Run from the repo root after
`pip install -e .`:  python lemma/seed/score_preview.py

This is the local mirror of the pod's automated scoring step — handy for a demo
walkthrough and for confirming the seed exercises every workflow branch.
"""

from __future__ import annotations

import glob
import json
import os

from redrob_ranker import score_candidate

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(HERE, "records")


def main() -> None:
    jd = json.load(open(os.path.join(RECORDS, "role_senior_ai.json"), encoding="utf-8"))["jd_text"]
    rows = []
    for path in sorted(glob.glob(os.path.join(RECORDS, "cand_*.json"))):
        payload = json.load(open(path, encoding="utf-8"))
        res = score_candidate(payload["resume_text"], jd)
        rows.append((payload["name"], res["score"], res["honeypot_flag"], res["honeypot_reason"]))

    rows.sort(key=lambda r: r[1], reverse=True)
    print(f"{'candidate':18} {'score':>7}  {'honeypot':>8}  outcome")
    print("-" * 72)
    for name, score, flag, reason in rows:
        outcome = "AUTO-REJECT" if flag else "-> review queue"
        print(f"{name:18} {score:7.3f}  {str(flag):>8}  {outcome}")
        if flag:
            print(f"{'':18} {'':>7}            {reason}")


if __name__ == "__main__":
    main()
