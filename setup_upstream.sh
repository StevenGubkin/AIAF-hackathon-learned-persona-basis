#!/usr/bin/env bash
# Clone the upstream repo (OzAmram/psm-mixture-test) into a git-ignored folder and install it in editable mode.
#
# Nothing from upstream is ever committed to this repo (third_party/ is in .gitignore). Upstream had no LICENSE file when
# reviewed, so do NOT copy its files into this repo, or share a repo containing them, without the author's permission.
#
# Usage:
#   ./setup_upstream.sh                       # clone/update, install with dependencies
#   UPSTREAM_NO_DEPS=1 ./setup_upstream.sh    # skip installing its dependencies (torch, transformers, ...)
#   UPSTREAM_REF=<commit-or-tag> ./setup_upstream.sh   # pin a specific upstream commit
#
# The commit actually used is written to UPSTREAM_COMMIT.txt; commit that file so results can cite the exact upstream version.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST="$ROOT/third_party/psm-mixture-test"
URL="https://github.com/OzAmram/psm-mixture-test.git"
REF="${UPSTREAM_REF:-}"

mkdir -p "$ROOT/third_party"
if [ -d "$DEST/.git" ]; then
  echo "Upstream already cloned at $DEST (fetching, not moving HEAD unless UPSTREAM_REF is set)"
  git -C "$DEST" fetch --quiet origin
else
  git clone --quiet "$URL" "$DEST"
fi
if [ -n "$REF" ]; then
  git -C "$DEST" checkout --quiet "$REF"
fi

HASH="$(git -C "$DEST" rev-parse HEAD)"
echo "$HASH" > "$ROOT/UPSTREAM_COMMIT.txt"

python3 -m pip install -e "$DEST" ${UPSTREAM_NO_DEPS:+--no-deps}
python3 -c "import persona_selection, pathlib; print('persona_selection import OK from', pathlib.Path(persona_selection.__file__).parent)"

echo
echo "Upstream commit: $HASH (recorded in UPSTREAM_COMMIT.txt)"
echo "Upstream data (questions, split, personas): $DEST/data   <- read by path; do not copy into this repo"
echo "Useful starting points: $DEST/data/questions_v1.jsonl, $DEST/data/holdout_qids.json, $DEST/data/prompts/basis/"
