# unlimited-svg-metal

Picture to SVG on Apple Silicon: a native Metal 4.1 runtime for [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)
(MIT). The model reads a picture through a 2048 px DeepEncoder (SAM ViT-B into CLIP-L, 1,057 image
tokens) and writes SVG with a 3.3B DeepSeek-V2 mixture of experts (12 layers, 64 experts, 6 routed
plus 2 shared per token, about 0.57B parameters active).

Imagineer runs it in-process for its SVG action: `libusvg.a` and the `CUsvg` Clang module, linked from
`~/Models/unlimited-svg-current`, the release `fornace-models install unlimited-svg` lays down.

## Use

```
./build.sh
build/unlimited-svg trace picture.png -o drawing.svg [--pack DIR] [--lane q8|f16|q4e]
```

`--pack` defaults to `~/Models/unlimited-svg-current`. The drawing is framed on the picture: its
`width` and `height` are the picture's pixels and its `viewBox` is the picture's rectangle in the
model's 1024 canvas, so the gray padding the model saw stays outside.

C ABI (`src/usvg.h`): `usvg_session_open` maps one release and keeps pipelines and buffers;
`usvg_trace_rgba8` traces straight RGBA8 and streams the text it decodes to a callback, which can stop
it; `usvg_finish_svg` turns any decoded prefix into a renderable document (cut after the last
complete tag, open elements closed, framed), which is how a host draws the SVG while it is written.

## How it runs

- Preprocessing is the reference's, byte for byte: Pillow's fixed-point bicubic `ImageOps.pad` to
  2048 on gray 127 (`src/image_prep.h`). Transparent pixels are composited over white.
- Vision runs in F16 GEMMs on the tensor units (MPP `matmul2d`) with an F32 residual stream, exact
  GELU, windowed and global SAM attention with decomposed relative positions, CLIP-L with quick GELU.
- Prefill runs the 1,060-token prompt as GEMMs; routed experts run as one GEMM per expert over its
  tokens.
- Decode never waits on the host: each step reads its input token from a GPU buffer and writes the
  next one, steps are encoded 16 to a command buffer with two in flight, and the host only reads the
  finished tokens. A step is 86 dispatches: per layer the RMSNorm, q|k|v projection, RoPE and cache
  write are one kernel, then split-K attention and its merge, the output projection, the router with
  its RMSNorm, routed plus shared gate/up in one kernel, and down with the weighted sum.

## Lanes

`scripts/convert.py HF_DIR OUT --lane LANE` writes `weights-<lane>.safetensors` (one mapped file,
bound as one Metal buffer), `vocab.bin` and `generation.json`.

| Lane | Language model | Size |
|---|---|---|
| `f16` | F16, the checkpoint itself | 6.38 GB |
| `q8` | INT8 matrices, one F32 scale per row | 3.60 GB |
| `q4e` | routed experts INT4 in groups of 32, the rest as `q8` | 2.58 GB |

The vision tower and projector stay F16 in every lane.

## Parity and scoring

- `scripts/reference.py` runs the released PyTorch code in FP32 and saves the prepared pixels,
  prompt ids, SAM, CLIP and projector features, prefill logits and greedy tokens.
- `unlimited-svg trace --dump DIR` writes the same tensors; `scripts/parity.py REF.npz DIR` compares.
- `scripts/score.py` rasterizes drawings with AppKit (`build/svg-render`) and reports SSIM and PSNR
  against the picture.

## Release

`scripts/cut_release.sh STORE LANE` stages the runtime, weights, vocabulary and card;
`fornace-models promote unlimited-svg STORE --repository matchbox::github/Fornace/unlimited-svg-metal
--commit <sha>` publishes it.
