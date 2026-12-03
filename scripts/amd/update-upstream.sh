#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cd "$ROOT"

echo "========== OLALA AMD UPSTREAM INTEGRATION =========="

test "$(git branch --show-current)" = "olala-amd-native"

test "$(git remote get-url upstream)" = \
    "https://github.com/OVHai-LLM/llama.cpp.git"

echo "========== FETCH UPSTREAM =========="

git fetch upstream main

BASE=$(python3 -c \
    'import json; print(json.load(open("porting/upstream-lock.json"))["commit"])')

LATEST=$(git rev-parse upstream/main)
CURRENT=$(git rev-parse HEAD)

echo "VALIDATED_UPSTREAM: $BASE"
echo "LATEST_UPSTREAM:    $LATEST"
echo "AMD_CURRENT:        $CURRENT"

git merge-base --is-ancestor "$BASE" "$CURRENT"
git merge-base --is-ancestor "$BASE" "$LATEST"

if [[ "$BASE" == "$LATEST" ]]; then
    echo "UPSTREAM STATUS: UP TO DATE"
    echo "INTEGRATION REQUIRED: NO"
    exit 0
fi

if git merge-base --is-ancestor "$LATEST" "$CURRENT"; then
    echo "UPSTREAM ALREADY PRESENT IN CURRENT HISTORY"
    echo "VALIDATION OR LOCK UPDATE REQUIRED"
    exit 1
fi

SHORT=$(git rev-parse --short=12 "$LATEST")

BRANCH="integration/ovh-$SHORT"

WORKTREE="$(dirname "$ROOT")/integration-ovh-$SHORT"

echo "========== INTEGRATION PLAN =========="

echo "Integration branch: $BRANCH"
echo "Integration directory: $WORKTREE"

echo "========== UPSTREAM CHANGES =========="

git diff --stat "$BASE" "$LATEST"

echo "========== PROTECTED FILES =========="

git diff --name-status "$BASE" "$LATEST" -- \
    ggml/src/ggml-cuda/mamba3-mimo.cu \
    ggml/src/ggml-cuda/mmf.cu \
    ggml/src/ggml-cuda/mmf.cuh \
    tests/test-backend-ops.cpp

if [[ "${1:-}" == "--dry-run" ]]; then
    echo "DRY RUN: COMPLETE"
    echo "MERGE: NOT PERFORMED"
    exit 0
fi

if [[ -e "$WORKTREE" ]]; then
    echo "ERROR: integration directory already exists"
    echo "$WORKTREE"
    exit 1
fi

if git show-ref --verify --quiet "refs/heads/$BRANCH"; then
    echo "ERROR: integration branch already exists"
    echo "$BRANCH"
    exit 1
fi

echo "========== CREATE ISOLATED WORKTREE =========="

git worktree add -b "$BRANCH" "$WORKTREE" "$CURRENT"

echo "========== MERGE OVH UPSTREAM =========="

if ! git -C "$WORKTREE" merge \
    --no-ff \
    -m "merge: integrate OVH upstream $SHORT" \
    "$LATEST"
then
    echo "========== MERGE BLOCKED =========="

    git -C "$WORKTREE" status --short

    echo "========== CONFLICTING FILES =========="

    git -C "$WORKTREE" diff \
        --name-only --diff-filter=U

    echo "INTEGRATION DIRECTORY: $WORKTREE"
    echo "MANUAL INTERVENTION REQUIRED"
    echo "STABLE AMD BRANCH: PRESERVED"
    echo "PUBLICATION: BLOCKED"

    exit 2
fi

echo "========== VERIFY INTEGRATION =========="

git -C "$WORKTREE" merge-base \
    --is-ancestor "$CURRENT" HEAD

git -C "$WORKTREE" merge-base \
    --is-ancestor "$LATEST" HEAD

test -z "$(git -C "$WORKTREE" status --porcelain)"

echo "========== INTEGRATION SUMMARY =========="

git -C "$WORKTREE" log -5 --oneline

echo "INTEGRATION COMMIT: $(git -C "$WORKTREE" rev-parse HEAD)"
echo "INTEGRATION BRANCH: $BRANCH"
echo "INTEGRATION DIRECTORY: $WORKTREE"

echo "========== UPSTREAM INTEGRATION COMPLETE =========="
echo "MERGE: PASS"
echo "STABLE AMD BRANCH: PRESERVED"
echo "UPSTREAM LOCK: NOT UPDATED"
echo "VALIDATION: REQUIRED"
echo "PUBLICATION: NOT PERFORMED"
