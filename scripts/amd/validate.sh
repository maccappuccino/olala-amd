#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ARCH="${AMD_ARCH:-gfx1201}"
BUILD="${AMD_BUILD_DIR:-$ROOT/build-amd-$ARCH}"
OUT="${AMD_VALIDATION_DIR:-$BUILD/validation}"
MODEL="${1:-}"

export AMD_ARCH="$ARCH"
export AMD_BUILD_DIR="$BUILD"

if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
    echo "Usage: $0 /path/to/olala.gguf"
    exit 1
fi

mkdir -p "$OUT"

echo "========== OLALA AMD VALIDATION =========="

echo "Architecture: $ARCH"
echo "Commit: $(git -C "$ROOT" rev-parse HEAD)"

echo "========== BINARY CHECK =========="

for program in llama-bench llama-cli
do
    test -x "$BUILD/bin/$program"
done

echo "BINARIES: PASS"

echo "========== RUNTIME PROFILE =========="

source "$ROOT/porting/profiles/$ARCH.env"

env | grep '^OLALA_HIP_MMF_' | sort

echo "========== BENCHMARK =========="

"$ROOT/scripts/amd/run.sh" llama-bench \
    -m "$MODEL" \
    -ngl 999 \
    -p 128,512,1024,2048 \
    -n 128 \
    -b 2048 \
    -ub 512 \
    -r 3 \
    2>&1 | tee "$OUT/benchmark.log"

echo "========== PERFORMANCE REPORT =========="

python3 - "$OUT/benchmark.log" <<'PY'
import re
import sys
from pathlib import Path

reference = {
    "pp128": 3288.22,
    "pp512": 6621.93,
    "pp1024": 6591.03,
    "pp2048": 6538.27,
    "tg128": 86.74,
}

results = {}

for line in Path(sys.argv[1]).read_text().splitlines():
    m = re.search(
        r'\|\s*(pp\d+|tg\d+)\s*\|\s*'
        r'([\d.]+)\s*(?:±|\+/-)',
        line
    )

    if m:
        results[m.group(1)] = float(m.group(2))

print(f"{'TEST':8} {'REFERENCE':>12} {'CURRENT':>12} {'DELTA':>10}")

for name, ref in reference.items():
    if name not in results:
        raise SystemExit(f"MISSING RESULT: {name}")

    val = results[name]
    delta = 100 * (val/ref - 1)

    print(
        f"{name:8} {ref:12.2f} "
        f"{val:12.2f} {delta:+9.3f}%"
    )

print("BENCHMARK EXECUTION: PASS")

import os

if os.environ.get("AMD_STRICT_REFERENCE") == "1":
    failures = [
        name for name, ref in reference.items()
        if results[name] < ref * 0.97
    ]

    if failures:
        print("PERFORMANCE REGRESSION: FAIL")
        print("FAILED TESTS:", ", ".join(failures))
        raise SystemExit(1)

    print("PERFORMANCE REGRESSION: PASS")
else:
    print("PERFORMANCE: REPORT ONLY")
print("REFERENCE: historical gfx1201 host")
print("NUMERICAL QUALITY: not tested")
PY

echo "========== VALIDATION COMPLETE =========="
