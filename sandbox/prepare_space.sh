#!/usr/bin/env bash
# Assemble a self-contained HuggingFace Space by vendoring the ranker code into
# this sandbox/ directory. The vendored copies (sandbox/src, sandbox/data) are
# gitignored in the main repo, so this keeps the main repo DRY while making
# sandbox/ deployable as-is.
#
# Usage (from anywhere):
#   bash sandbox/prepare_space.sh
#
# Then deploy the Space:
#   cd sandbox
#   git init && git add -A && git commit -m "deploy redrob ranker space"
#   git remote add space https://huggingface.co/spaces/<USER>/<SPACE>
#   git push space main        # (HF Spaces use 'main'; use --force on first push if needed)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

rm -rf "$HERE/src" "$HERE/data"
cp -r "$REPO/src" "$HERE/src"
cp -r "$REPO/data" "$HERE/data"
# Drop caches that may have been copied along.
find "$HERE/src" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

echo "Vendored src/ and data/ into $HERE"
echo "Space contents now self-contained. Files:"
ls -1 "$HERE"
echo
echo "Next: cd sandbox && git init && git add -A && git commit -m 'deploy' && push to your HF Space remote."
