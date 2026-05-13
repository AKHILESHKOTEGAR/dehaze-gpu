#!/usr/bin/env bash
# Build script — detects CUDA/OpenCL automatically via CMake.
# Usage: ./scripts/build.sh [Release|Debug] [extra cmake args...]

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_TYPE="${1:-Release}"
shift 2>/dev/null || true

BUILD_DIR="$ROOT/build"
mkdir -p "$BUILD_DIR"

echo "=== Configuring ($BUILD_TYPE) ==="
cmake -S "$ROOT" -B "$BUILD_DIR" \
      -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
      "$@"

echo "=== Building ==="
cmake --build "$BUILD_DIR" --parallel "$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)"

echo ""
echo "Binary: $BUILD_DIR/dehaze"
echo ""
echo "Quick test:"
echo "  $BUILD_DIR/dehaze -i /path/to/hazy.jpg -o out.jpg --show -b auto"
