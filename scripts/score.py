"""Fidelity of traced SVGs: each SVG is rasterized by AppKit (build/svg-render) at its picture's
size scaled to 512 px on the long side, and compared with the picture composited over white.

    .venv/bin/python scripts/score.py PICTURE.png DRAWING.svg [PICTURE.png DRAWING.svg ...]

Prints one JSON line per pair: SSIM on luma (11 px Gaussian window, sigma 1.5) and PSNR on RGB.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

RENDER = Path(__file__).resolve().parent.parent / "build" / "svg-render"


def luma(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def ssim(x, y):
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    w = (g[:, None] * g[None, :])[None, None]
    x = torch.from_numpy(x)[None, None].double()
    y = torch.from_numpy(y)[None, None].double()
    w = w.double()
    mx, my = F.conv2d(x, w), F.conv2d(y, w)
    sxx = F.conv2d(x * x, w) - mx * mx
    syy = F.conv2d(y * y, w) - my * my
    sxy = F.conv2d(x * y, w) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(s.mean())


def main():
    args = sys.argv[1:]
    for picture, drawing in zip(args[0::2], args[1::2]):
        im = Image.open(picture).convert("RGBA")
        white = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(white, im).convert("RGB")
        scale = 512 / max(im.size)
        size = (max(1, round(im.size[0] * scale)), max(1, round(im.size[1] * scale)))
        ref = np.asarray(im.resize(size, Image.Resampling.LANCZOS), dtype=np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.png"
            r = subprocess.run([str(RENDER), drawing, str(out), str(size[0]), str(size[1])], capture_output=True, text=True)
            if r.returncode:
                print(json.dumps({"picture": picture, "drawing": drawing, "error": r.stderr.strip()}))
                continue
            got = np.asarray(Image.open(out).convert("RGB"), dtype=np.float64)
        mse = float(((got - ref) ** 2).mean())
        print(json.dumps({"picture": Path(picture).name, "drawing": drawing, "ssim": round(ssim(luma(got), luma(ref)), 4),
                          "psnr": round(10 * np.log10(255 ** 2 / max(mse, 1e-9)), 2)}))


if __name__ == "__main__":
    main()
