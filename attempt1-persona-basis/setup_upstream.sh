#!/usr/bin/env bash
# Clone the upstream repo (OzAmram/psm-mixture-test) into the git-ignored third_party/ folder, at the commit this repo was
# tested against (UPSTREAM_COMMIT.txt). persona_basis.py imports upstream code and reads its data by path from there, so no
# install is needed.
#
# Upstream is MIT-licensed (since commit c57238e). We still depend on it from this git-ignored checkout instead of vendoring it.
#
# Usage:
#   ./setup_upstream.sh                                  # clone (or fetch) and check out the pinned commit
#   UPSTREAM_REF=<commit-or-branch> ./setup_upstream.sh  # use another upstream version (re-test; updates UPSTREAM_COMMIT.txt)
#   UPSTREAM_INSTALL=1 ./setup_upstream.sh               # also `pip install -e` it (needs Python >= 3.11; only for running
#                                                        # upstream's own scripts by hand)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST="$ROOT/third_party/psm-mixture-test"
URL="https://github.com/OzAmram/psm-mixture-test.git"
PINNED="$(cat "$ROOT/UPSTREAM_COMMIT.txt" 2>/dev/null || true)"
REF="${UPSTREAM_REF:-$PINNED}"

mkdir -p "$ROOT/third_party"
if [ -d "$DEST/.git" ]; then
  git -C "$DEST" fetch --quiet origin
else
  git clone --quiet "$URL" "$DEST"
fi
if [ -n "$REF" ]; then
  git -C "$DEST" checkout --quiet "$REF"
fi

HASH="$(git -C "$DEST" rev-parse HEAD)"
if [ -n "$PINNED" ] && [ "$HASH" != "$PINNED" ]; then
  echo "NOTE: upstream is at $HASH, not the tested $PINNED; UPSTREAM_COMMIT.txt updated. Re-run ./run_smoke.sh."
fi
echo "$HASH" > "$ROOT/UPSTREAM_COMMIT.txt"

if [ -n "${UPSTREAM_INSTALL:-}" ]; then
  python3 -m pip install -e "$DEST"
fi
echo "Upstream at $DEST, commit $HASH"
