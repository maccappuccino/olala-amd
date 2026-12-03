#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ARCH="${AMD_ARCH:-gfx1201}"
BUILD="${AMD_BUILD_DIR:-$ROOT/build-amd-$ARCH}"
PROFILE="$ROOT/porting/profiles/$ARCH.env"

if [[ ! -f "$PROFILE" ]]; then
    echo "ERROR: no validated profile for $ARCH"
    exit 1
fi

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <llama executable> [arguments...]"
    exit 1
fi

source "$PROFILE"

PROGRAM="$1"
shift

case "$PROGRAM" in
    llama-cli|llama-server|llama-bench|olala-generate|olala-logits)
        ;;
    *)
        echo "ERROR: unsupported executable: $PROGRAM"
        exit 1
        ;;
esac

exec "$BUILD/bin/$PROGRAM" "$@"
