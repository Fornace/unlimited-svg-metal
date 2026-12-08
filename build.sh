#!/usr/bin/env bash
# Builds build/usvg.metallib, build/libusvg.a, build/unlimited-svg and the scoring rasterizer build/svg-render.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="$ROOT/build"
mkdir -p "$BUILD"

METAL_FLAGS=(-std=metal4.1 -O3 -fno-fast-math)
xcrun -sdk macosx metal "${METAL_FLAGS[@]}" -c "$ROOT/shaders/usvg.metal" -o "$BUILD/usvg.air"
xcrun -sdk macosx metallib "$BUILD/usvg.air" -o "$BUILD/usvg.metallib"

CXXFLAGS=(-std=c++17 -O3 -fobjc-arc -fno-math-errno -Wall -Wextra -Wno-unused-parameter
          -mmacosx-version-min=26.0 -I "$ROOT/src")
xcrun clang++ "${CXXFLAGS[@]}" -c "$ROOT/src/usvg.mm" -o "$BUILD/usvg.o"
rm -f "$BUILD/libusvg.a"
xcrun ar rcs "$BUILD/libusvg.a" "$BUILD/usvg.o"
xcrun clang++ "${CXXFLAGS[@]}" "$ROOT/tools/main.mm" "$BUILD/libusvg.a" -o "$BUILD/unlimited-svg" \
  -framework Foundation -framework Metal -framework CoreGraphics -framework ImageIO
xcrun clang++ "${CXXFLAGS[@]}" "$ROOT/tools/render.mm" -o "$BUILD/svg-render" -framework AppKit
echo "built $BUILD/usvg.metallib $BUILD/libusvg.a $BUILD/unlimited-svg $BUILD/svg-render"
