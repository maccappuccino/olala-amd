#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ARCH="${AMD_ARCH:-gfx1201}"
ROCM="${ROCM_PATH:-/opt/rocm}"
GRAPHS="${AMD_HIP_GRAPHS:-OFF}"

case "$GRAPHS" in
    ON)
        DEFAULT_BUILD="$ROOT/build-amd-$ARCH-graphs"
        ;;
    OFF)
        DEFAULT_BUILD="$ROOT/build-amd-$ARCH"
        ;;
    *)
        echo "ERROR: AMD_HIP_GRAPHS must be ON or OFF" >&2
        exit 1
        ;;
esac

BUILD="${AMD_BUILD_DIR:-$DEFAULT_BUILD}"
JOBS="${AMD_BUILD_JOBS:-8}"

if [[ "$ARCH" != "gfx1201" ]]; then
    echo "ERROR: architecture not yet validated: $ARCH"
    exit 1
fi

if [[ ! -x "$ROCM/lib/llvm/bin/clang++" ]]; then
    echo "ERROR: ROCm compiler not found"
    echo "Set ROCM_PATH to your ROCm installation."
    exit 1
fi

ARGS=(
    -S "$ROOT"
    -B "$BUILD"
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_PREFIX_PATH="$ROCM"
    -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++"
    -DCMAKE_HIP_ARCHITECTURES="$ARCH"
    -DGPU_TARGETS="$ARCH"
    -DCMAKE_HIP_FLAGS=-DOLALA_M3_WAVE_COEFS=1
    -DGGML_HIP=ON
    -DGGML_CUDA=OFF
    -DGGML_VULKAN=OFF
    -DGGML_HIP_GRAPHS="$GRAPHS"
    -DGGML_HIP_NO_VMM=ON
    -DGGML_HIP_MMQ_MFMA=ON
    -DGGML_HIP_RCCL=OFF
    -DGGML_CUDA_FA=ON
    "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16"
    -DGGML_NATIVE=ON
    -DLLAMA_BUILD_TESTS=ON
    -DLLAMA_BUILD_SERVER=ON
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_UI=OFF
    -DLLAMA_USE_PREBUILT_UI=ON
    -DLLAMA_UI_HF_VERSION=b11368
)

echo "Architecture: $ARCH"
echo "ROCm: $ROCM"
echo "Build directory: $BUILD"
echo "HIP Graphs: $GRAPHS"

if [[ -f "$BUILD/CMakeCache.txt" ]]; then
    EXISTING_GRAPHS="$(
        sed -n 's/^GGML_HIP_GRAPHS:BOOL=//p' \
            "$BUILD/CMakeCache.txt"
    )"

    if [[ -n "$EXISTING_GRAPHS" &&
          "$EXISTING_GRAPHS" != "$GRAPHS" ]]; then
        echo "ERROR: existing build uses HIP Graphs=$EXISTING_GRAPHS" >&2
        echo "Select a separate AMD_BUILD_DIR." >&2
        exit 1
    fi
fi

if [[ "${1:-}" == "--dry-run" ]]; then
    printf '%q ' cmake "${ARGS[@]}"
    printf '\n'
    printf '%q ' cmake --build "$BUILD" -j "$JOBS"
    printf '\n'
    exit 0
fi

cmake "${ARGS[@]}"
cmake --build "$BUILD" -j "$JOBS"
