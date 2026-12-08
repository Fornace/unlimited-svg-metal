"""Compare a runtime dump (unlimited-svg trace --dump DIR) with a reference npz (scripts/reference.py).

    .venv/bin/python scripts/parity.py REF.npz DUMP_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np


def rel(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return {
        "rel_l2": float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
        "max_abs": float(np.abs(a - b).max()),
        "cos": float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)),
    }


def main():
    ref = np.load(sys.argv[1])
    d = Path(sys.argv[2])
    out = {}
    load = lambda n, shape: np.fromfile(d / n, dtype=np.float32).reshape(shape)
    if (d / "sam.f32").exists():
        sam = ref["sam"][0].reshape(1024, 1024).T          # [C, 32, 32] -> [pixel, C]
        out["sam"] = rel(load("sam.f32", (1024, 1024)), sam)
    if (d / "clip.f32").exists():
        out["clip"] = rel(load("clip.f32", (1025, 1024)), ref["clip"][0])
    if (d / "projector.f32").exists():
        out["projector"] = rel(load("projector.f32", (1024, 1280)), ref["projector"][0])
    if (d / "prefill_logits.f32").exists():
        lg = np.fromfile(d / "prefill_logits.f32", dtype=np.float32)
        rl = ref["prefill_logits"]
        r = rel(lg, rl)
        r["argmax"] = [int(lg.argmax()), int(rl.argmax())]
        r["top5_overlap"] = len(set(np.argsort(-lg)[:5]) & set(np.argsort(-rl)[:5]))
        out["prefill_logits"] = r
    if (d / "step_logits.f32").exists():
        sl = np.fromfile(d / "step_logits.f32", dtype=np.float32).reshape(-1, 129280)
        out["step_logits"] = []
        for i, lg in enumerate(sl[: len(ref["step_logits"])]):
            rl = ref["step_logits"][i]
            r = rel(lg, rl)
            r["argmax"] = [int(lg.argmax()), int(rl.argmax())]
            out["step_logits"].append(r)
    if (d / "tokens.i32").exists():
        tk = np.fromfile(d / "tokens.i32", dtype=np.int32)
        rt = ref["tokens"]
        n = min(len(tk), len(rt))
        same = int(np.argmax(tk[:n] != rt[:n])) if (tk[:n] != rt[:n]).any() else n
        out["tokens"] = {"compared": n, "identical_prefix": same}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
