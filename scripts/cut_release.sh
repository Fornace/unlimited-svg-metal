#!/usr/bin/env bash
# Stage a release store for `fornace-models promote unlimited-svg STORE`.
#
#   scripts/cut_release.sh STORE_DIR LANE [PACKS_DIR]
#
# STORE_DIR gets the runtime (libusvg.a, include/, usvg.metallib, bin/unlimited-svg), the lane's
# weights (APFS clone), vocab.bin and generation.json naming the lane. Run ./build.sh first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STORE="$1"
LANE="$2"
PACKS="${3:-$HOME/works/artifacts/unlimited-svg/packs}"
[ -e "$STORE" ] && { echo "$STORE exists" >&2; exit 1; }
mkdir -p "$STORE/include" "$STORE/bin"
cp -c "$PACKS/weights-$LANE.safetensors" "$STORE/"
cp "$PACKS/vocab.bin" "$STORE/"
python3 - "$PACKS/generation.json" "$STORE/generation.json" "$LANE" <<'PY'
import json, sys
card = json.load(open(sys.argv[1]))
card["lane"] = sys.argv[3]
open(sys.argv[2], "w").write(json.dumps(card, indent=2) + "\n")
PY
cp "$ROOT/build/usvg.metallib" "$ROOT/build/libusvg.a" "$STORE/"
cp "$ROOT/src/usvg.h" "$ROOT/include/module.modulemap" "$STORE/include/"
cp "$ROOT/build/unlimited-svg" "$STORE/bin/"
du -sh "$STORE"
