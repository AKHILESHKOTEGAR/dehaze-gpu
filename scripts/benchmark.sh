#!/usr/bin/env bash
# Benchmark all three backends on a single image.
# Usage: ./scripts/benchmark.sh <image_path> [n_repeats]

set -e
IMG="${1:?Usage: benchmark.sh <image> [n_repeats]}"
N="${2:-20}"
BIN="$(dirname "$0")/../build/dehaze"

if [ ! -f "$BIN" ]; then
    echo "Build first: ./scripts/build.sh"
    exit 1
fi

echo "Image: $IMG   Repeats: $N"
echo ""
echo "--- CPU ---"
"$BIN" -i "$IMG" -b cpu --benchmark "$N"
echo ""
echo "--- CUDA ---"
"$BIN" -i "$IMG" -b cuda --benchmark "$N"
echo ""
echo "--- OpenCL ---"
"$BIN" -i "$IMG" -b opencl --benchmark "$N"
