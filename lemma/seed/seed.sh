#!/usr/bin/env bash
# Seed the redrob-hire pod with one open role + five candidates.
#
# Records do NOT travel through `lemma pods import` — run this AFTER the pod is
# created, imported, and selected:
#
#   lemma auth login
#   lemma pods create redrob-hire            # create the empty pod shell
#   lemma pods import ./lemma                 # import tables/functions/agent/workflow/app
#   lemma pods select redrob-hire             # (or pass --pod to each command below)
#   bash lemma/seed/seed.sh
#
# Each candidate insert fires the `intake-to-decision` workflow (DATASTORE INSERT
# trigger): the scorer agent scores it, the honeypot is auto-rejected, and the
# genuine candidates land in the review queue ranked by fit score.
set -euo pipefail

LEMMA="${LEMMA:-lemma}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REC="$DIR/records"

echo "==> Seeding job_roles (must exist before candidates so the scorer finds the JD)"
"$LEMMA" records create job_roles --file "$REC/role_senior_ai.json"

echo "==> Seeding candidates (each insert triggers intake-to-decision)"
for f in "$REC"/cand_*.json; do
  echo "    - $(basename "$f")"
  "$LEMMA" records create candidates --file "$f"
  sleep 2
done

echo
echo "Done. Verify:"
echo "  lemma workflows runs list intake-to-decision      # one run per candidate"
echo "  lemma records list candidates --limit 10          # Karan Malhotra -> rejected (honeypot); rest -> in_review"
echo "Then open the app (hire-app) to approve/reject from the Review Queue."
