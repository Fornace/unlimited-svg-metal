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
  SAM's four global layers and CLIP attend on the tensor units too (`attn_flash64`): 16 queries of
  one head per threadgroup, Q.K and P.V as `matmul2d`, an F32 online softmax with P rounded to F16.
- Prefill runs the 1,060-token prompt as GEMMs; routed experts run as one grouped GEMM per expert
  matrix over every (expert, 64-row block).
- Decode never waits on the host: each step reads its input token from a GPU buffer and writes the
  next one, steps are encoded 16 to a command buffer with two in flight (ordered by one `MTLEvent`),
  and the host only reads the finished tokens. A step is 86 dispatches: per layer the RMSNorm, q|k|v
  projection, RoPE and cache write are one kernel, then split-K attention (one 32-key block per
  simdgroup up to 8,192 keys) and its merge, the output projection, the router with its RMSNorm (one
  threadgroup per expert), routed plus shared gate/up in one kernel that also picks the top 6
  experts, and down with the weighted sum. The cache keeps keys in F16 and values in int8 with one
  scale per (layer, head, position): int8 keys, with one scale per row or per 32 dimensions, moved
  the charts' next-token distributions ten times farther from the F16 weights than `q8` does, while
  int8 values leave them as close as the F16 cache.
- Decoding follows the card: greedy on flat graphics, temperature 0.5 with top-k 50 on photos and
  other continuous-tone pictures, where greedy decoding can repeat one shape until the budget runs
  out. A picture is flat when at least 90% of it, averaged to about 256 px, falls in its 8 most
  common colors at 4 bits per channel (diagrams and charts measure 98 to 99%, photos and renders 20
  to 86%). Sampling is seeded, so a picture always gives the same drawing.

## Lanes

`scripts/convert.py HF_DIR OUT --lane LANE` writes `weights-<lane>.safetensors` (one mapped file,
bound as one Metal buffer), `vocab.bin` and `generation.json`.

| Lane | Language model | Size |
|---|---|---|
| `f16` | F16, the checkpoint itself | 6.69 GB |
| `q8` | INT8 matrices, one F32 scale per row | 3.77 GB |
| `q4e` | routed experts INT4 in groups of 32, the rest as `q8` | 2.70 GB |

The vision tower and projector stay F16 in every lane. Releases ship `q8`.

On 8 pictures (4 flat graphics, 4 photos and renders) with greedy decoding up to 12,000 tokens on
the M5 Max (`~/works/artifacts/unlimited-svg/eval-20261208/`):

| Lane | Mean SSIM of the rendered drawing | Finished | Decode, all runs |
|---|---|---|---|
| `f16` | 0.852 | 7 of 8 | 216 tokens/s |
| `q8` | 0.859 | 6 of 8 | 270 tokens/s |
| `q4e` | 0.861 | 7 of 8, one with broken markup | 286 tokens/s |

`q8` draws like `f16`; `q4e` wrote malformed markup on the line chart and moves prefill logits to
cosine 0.83 against FP32. Those runs predate the decode work below. At the card's settings `q8`
finishes all 8; a fresh `unlimited-svg trace` takes 0.84 to 1.39 s on the charts, with vision 0.28 s
and prefill 0.09 s on every picture (0.22 s and 0.05 s in a warm session). Decode runs 533 to 574
tokens/s on the charts and 431 to 496 tokens/s on the photos, whose sampled drawings run 2,700 to
22,000 tokens across seeds. Decode is memory bound: a step reads 577 MB of `q8` weights and 46,560
bytes of cache per position, 1.24 ms at 1,500 positions and 2.18 ms at 12,000 at the measured
520 GB/s, and takes 1.74 and 2.70 ms.

## Parity and scoring

- `scripts/reference.py` runs the released PyTorch code in FP32 and saves the prepared pixels,
  prompt ids, SAM, CLIP and projector features, prefill logits and greedy tokens.
- `unlimited-svg trace --dump DIR` writes the same tensors and the first four decode steps' logits;
  `scripts/parity.py REF.npz DIR` compares. In `f16`, SAM, CLIP and projector features match the
  FP32 reference to cosine 0.99999 and prefill and step logits to 0.999993 or better, and greedy
  tokens match 128 of 128 (sample) and 256 of 256 (line chart); on the flowchart they part at token
  38, where the reference's top two logits are 0.13 apart.
- `scripts/score.py` rasterizes drawings with AppKit (`build/svg-render`) and reports SSIM and PSNR
  against the picture.

## Release

`scripts/cut_release.sh STORE LANE` stages the runtime, weights, vocabulary and card;
`fornace-models promote unlimited-svg STORE --repository matchbox::github/Fornace/unlimited-svg-metal
--commit <sha>` publishes it.
