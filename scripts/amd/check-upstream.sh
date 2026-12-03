#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cd "$ROOT"

echo "========== OLALA AMD UPSTREAM CHECK =========="

test "$(git remote get-url upstream)" = \
    "https://github.com/OVHai-LLM/llama.cpp.git"

echo "========== FETCH OVH UPSTREAM =========="

git fetch upstream main

echo "========== ANALYZE UPSTREAM IMPACT =========="

python3 - <<'PY'
import json
import subprocess
from pathlib import Path

def git(*args):
    return subprocess.check_output(
        ["git", *args],
        text=True
    ).strip()

lock = json.loads(
    Path("porting/upstream-lock.json").read_text()
)

base = lock["commit"]
latest = git("rev-parse", "upstream/main")
current = git("rev-parse", "HEAD")

print("VALIDATED_UPSTREAM:", base)
print("LATEST_UPSTREAM:   ", latest)
print("LOCAL_AMD:         ", current)

for label, revision in [
    ("AMD", current),
    ("OVH", latest)
]:
    check = subprocess.run(
        ["git", "merge-base", "--is-ancestor",
         base, revision]
    )

    if check.returncode != 0:
        raise SystemExit(
            f"ABORT: {label} history diverges "
            "from the validated upstream reference"
        )

if base == latest:
    print("NEW_UPSTREAM_COMMITS: 0")
    print("UPSTREAM STATUS: UP TO DATE")
    print("INTEGRATION REQUIRED: NO")
    raise SystemExit(0)

count = git(
    "rev-list", "--count",
    f"{base}..{latest}"
)

print("NEW_UPSTREAM_COMMITS:", count)

amd_files = set(
    git(
        "diff", "--name-only",
        base, current
    ).splitlines()
)

ovh_files = set(
    git(
        "diff", "--name-only",
        base, latest
    ).splitlines()
)

overlap = amd_files & ovh_files

protected = {
    "ggml/src/ggml-cuda/mamba3-mimo.cu",
    "ggml/src/ggml-cuda/mmf.cu",
    "ggml/src/ggml-cuda/mmf.cuh",
    "tests/test-backend-ops.cpp",
}

affected = protected & ovh_files

print()
print("========== CHANGE SUMMARY ==========")

print("AMD_MODIFIED_FILES:", len(amd_files))
print("OVH_MODIFIED_FILES:", len(ovh_files))
print("SHARED_MODIFIED_FILES:", len(overlap))
print("PROTECTED_FILES_CHANGED:", len(affected))

print()
print("========== OVERLAPPING FILES ==========")

for name in sorted(overlap):
    print(name)

if not overlap:
    print("NONE")

print()
print("========== PROTECTED AMD SOURCES ==========")

for name in sorted(protected):
    status = (
        "CHANGED BY OVH"
        if name in affected
        else "UNCHANGED"
    )

    print(f"{status:16} {name}")

print()
print("========== RELATED GPU CHANGES ==========")

related = [
    name for name in sorted(ovh_files)
    if name.startswith((
        "ggml/src/ggml-cuda/",
        "ggml/src/ggml-hip/",
        "src/models/olala",
    ))
]

for name in related:
    print(name)

if not related:
    print("NONE")

print()
print("========== RECENT OVH COMMITS ==========")

print(git(
    "log", "-20", "--oneline",
    f"{base}..{latest}"
))

print()
print("========== INTEGRATION RISK ==========")

if affected:
    print("RISK: HIGH")
    print("Protected AMD sources modified")
elif overlap or related:
    print("RISK: MEDIUM")
    print("Shared or related GPU files modified")
else:
    print("RISK: LOW")
    print("No direct AMD source overlap detected")

print("INTEGRATION REQUIRED: YES")
print("VALIDATION REQUIRED: YES")
PY

echo "========== UPSTREAM CHECK COMPLETE =========="
echo "SOURCE MODIFICATIONS: NONE"
echo "MERGE: NOT PERFORMED"
echo "PUBLICATION: NOT PERFORMED"
