#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
    cat <<'HELP'
Usage:
  scripts/amd/run-profile.sh PROFILE TOOL [arguments...]

Profiles:
  gfx1201
  gfx1201-graphs
  gfx1201-q8-wide
  gfx1201-q8-wide-graphs

Environment:
  AMD_GPU_INDEX   Physical GPU index (default: 0)
  AMD_BUILD_DIR   Override the selected build directory

Tools:
  llama-cli
  llama-completion
  llama-server
  llama-bench
  olala-generate
  olala-logits

Experimental profiles are opt-in.
Only RDNA4 gfx1201 has been validated.
HELP
}

if [[ "${1:-}" == "--help" || $# -lt 2 ]]; then
    usage
    exit 0
fi

PROFILE="$1"
TOOL="$2"

shift 2

case "$PROFILE" in
    gfx1201|gfx1201-q8-wide)
        DEFAULT_BUILD="$ROOT/build-amd-gfx1201"
        EXPECT_GRAPHS=OFF
        ;;
    gfx1201-graphs|gfx1201-q8-wide-graphs)
        DEFAULT_BUILD="$ROOT/build-amd-gfx1201-graphs"
        EXPECT_GRAPHS=ON
        ;;
    *)
        echo "Unsupported AMD profile: $PROFILE" >&2
        exit 1
        ;;
esac

case "$TOOL" in
    llama-cli|llama-completion|llama-server|llama-bench|olala-generate|olala-logits)
        ;;
    *)
        echo "Unsupported tool: $TOOL" >&2
        exit 1
        ;;
esac

BUILD="${AMD_BUILD_DIR:-$DEFAULT_BUILD}"
BIN="$BUILD/bin"

test -x "$BIN/$TOOL"
test -x "$BIN/llama-bench"
test -f "$BUILD/CMakeCache.txt"

if ! grep -q "^GGML_HIP_GRAPHS:BOOL=${EXPECT_GRAPHS}$" \
    "$BUILD/CMakeCache.txt"; then
    echo "Build configuration does not match profile." >&2
    echo "Expected GGML_HIP_GRAPHS=$EXPECT_GRAPHS" >&2
    exit 1
fi

while IFS= read -r var; do
    unset "$var"
done < <(compgen -v | grep '^OLALA_HIP_' || true)

set -a
source "$ROOT/porting/profiles/gfx1201.env"

OLALA_HIP_Q8_WIDE=0

if [[ "$PROFILE" != gfx1201 ]]; then
    source "$ROOT/porting/profiles/$PROFILE.env"
fi

set +a

source "$ROOT/scripts/amd/select-gpu.sh"

DEVICES="$("$BIN/llama-bench" --list-devices 2>&1)"

if ! grep -q 'found 1 ROCm devices' <<< "$DEVICES" ||
   ! grep -q 'gfx1201' <<< "$DEVICES" ||
   grep -q 'gfx1036' <<< "$DEVICES"; then

    printf '%s\n' "$DEVICES" >&2
    echo "GPU isolation or architecture check failed." >&2
    exit 1
fi

echo "AMD profile: $PROFILE" >&2
echo "HIP Graphs: $EXPECT_GRAPHS" >&2
echo "Wide INT8: $OLALA_HIP_Q8_WIDE" >&2
echo "HIP_VISIBLE_DEVICES: $HIP_VISIBLE_DEVICES" >&2
echo "Build: $BUILD" >&2

exec "$BIN/$TOOL" "$@"
