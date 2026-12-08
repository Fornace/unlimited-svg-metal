"""Pack the released Unlimited-SVG checkpoint for the Metal runtime.

    .venv/bin/python scripts/convert.py HF_DIR OUT_DIR --lane q8|f16|q4e

Writes OUT_DIR/weights-<lane>.safetensors (16 KiB aligned data section, 256 byte aligned tensors,
so the runtime maps the file and binds it as one Metal buffer), OUT_DIR/vocab.bin (token bytes)
and OUT_DIR/generation.json (prompt ids and the card's settings).

Every source tensor is BF16. F16 holds BF16 exactly apart from values under the F16 subnormal
step (about 0.02 % of values, all below 6e-5 in magnitude), so the f16 lane is the checkpoint.
Lanes differ only in the language model's matrices:
  f16  every matrix F16
  q8   every language-model matrix INT8 with one F32 scale per output row (symmetric, absmax/127)
  q4e  routed experts INT4 in groups of 32 (symmetric, F16 scale per group), everything else as q8
The vision tower, projector, norms, router and biases are F16/F32 in every lane.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

DATA_ALIGN = 16384
TENSOR_ALIGN = 256

SAM_GLOBAL = (2, 5, 8, 11)
GRID = 128          # 2048 / 16
CLIP_GRID = 32      # 1024 SAM features -> 32 x 32


class Pack:
    def __init__(self):
        self.items = []   # (name, dtype, shape, bytes)

    def add(self, name, array, dtype):
        a = np.ascontiguousarray(array)
        if dtype == "F16":
            a = a.astype(np.float16)
        elif dtype == "F32":
            a = a.astype(np.float32)
        elif dtype == "I8":
            assert a.dtype == np.int8
        elif dtype == "U8":
            assert a.dtype == np.uint8
        else:
            raise ValueError(dtype)
        self.items.append((name, dtype, list(a.shape), a.tobytes()))

    def write(self, path, metadata):
        header = {"__metadata__": metadata}
        offset = 0
        for name, dtype, shape, raw in self.items:
            offset = (offset + TENSOR_ALIGN - 1) // TENSOR_ALIGN * TENSOR_ALIGN
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
            offset += len(raw)
        text = json.dumps(header, separators=(",", ":")).encode()
        start = (8 + len(text) + DATA_ALIGN - 1) // DATA_ALIGN * DATA_ALIGN
        text += b" " * (start - 8 - len(text))
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(text)))
            f.write(text)
            assert f.tell() == start
            pos = 0
            for name, dtype, shape, raw in self.items:
                pad = (pos + TENSOR_ALIGN - 1) // TENSOR_ALIGN * TENSOR_ALIGN - pos
                f.write(b"\0" * pad)
                f.write(raw)
                pos += pad + len(raw)
        return start + pos


def q8_rows(w):
    """Symmetric INT8 with one scale per output row."""
    w = w.float()
    scale = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q.numpy(), scale.numpy().astype(np.float32)


def q4_groups(w, group=32):
    """Symmetric INT4 in groups along the input axis, two codes per byte (low nibble first),
    codes stored as value + 8 in 1..15."""
    w = w.float()
    rows, cols = w.shape
    g = w.view(rows, cols // group, group)
    scale = g.abs().amax(dim=2).clamp(min=1e-12) / 7.0
    q = torch.round(g / scale[:, :, None]).clamp(-7, 7).to(torch.int16) + 8
    q = q.view(rows, cols).numpy().astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale.numpy().astype(np.float16)


def interleave_rows(gate, up):
    """[I, C] gate and up -> [2I, C] with gate_i at row 2i and up_i at row 2i + 1."""
    out = torch.empty((gate.shape[0] * 2, gate.shape[1]), dtype=gate.dtype)
    out[0::2] = gate
    out[1::2] = up
    return out


def conv3x3_im2col(w):
    """[OC, IC, 3, 3] -> [OC, 9 * IC] with columns ordered (ky, kx, ic)."""
    oc, ic = w.shape[:2]
    return w.permute(0, 2, 3, 1).reshape(oc, 9 * ic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--lane", default="q8", choices=["f16", "q8", "q4e"])
    ap.add_argument("--meta-only", action="store_true", help="only vocab.bin and generation.json")
    args = ap.parse_args()
    hf = Path(args.hf_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights = next(hf.glob("model*.safetensors"))
    config = json.loads((hf / "config.json").read_text())
    if args.meta_only:
        write_vocab(hf, out / "vocab.bin", config["vocab_size"])
        write_generation(hf, out / "generation.json")
        return

    pack = Pack()
    stats = {}
    with safe_open(weights, "pt") as f:
        t = lambda n: f.get_tensor(n)

        def matrix(name, w):
            """A language-model matrix in the lane's format."""
            if args.lane == "f16":
                pack.add(name, w.float().numpy(), "F16")
                return
            q, s = q8_rows(w)
            err = (torch.from_numpy(q).float() * torch.from_numpy(s)[:, None] - w.float()).norm() / w.float().norm()
            stats.setdefault("q8", []).append(float(err))
            pack.add(name + ".q", q, "I8")
            pack.add(name + ".s", s, "F32")

        def expert_matrix(name, w):
            if args.lane != "q4e":
                matrix(name, w)
                return
            q, s = q4_groups(w)
            pack.add(name + ".q4", q, "U8")
            pack.add(name + ".g", s, "F16")

        # ---- SAM ViT-B ----
        p = "model.sam_model."
        pack.add("sam.patch.w", t(p + "patch_embed.proj.weight").float().reshape(768, -1).numpy(), "F16")
        pack.add("sam.patch.b", t(p + "patch_embed.proj.bias").float().numpy(), "F32")
        pos = t(p + "pos_embed").float().permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(GRID, GRID), mode="bicubic", antialias=True, align_corners=False)
        pack.add("sam.pos", pos.permute(0, 2, 3, 1).reshape(GRID * GRID, 768).numpy(), "F16")
        for i in range(12):
            b = f"{p}blocks.{i}."
            s = f"sam.{i}."
            for a, n in (("norm1", "norm1"), ("norm2", "norm2")):
                pack.add(s + a + ".w", t(b + n + ".weight").float().numpy(), "F32")
                pack.add(s + a + ".b", t(b + n + ".bias").float().numpy(), "F32")
            pack.add(s + "qkv.w", t(b + "attn.qkv.weight").float().numpy(), "F16")
            pack.add(s + "qkv.b", t(b + "attn.qkv.bias").float().numpy(), "F32")
            pack.add(s + "proj.w", t(b + "attn.proj.weight").float().numpy(), "F16")
            pack.add(s + "proj.b", t(b + "attn.proj.bias").float().numpy(), "F32")
            for axis in ("h", "w"):
                r = t(b + f"attn.rel_pos_{axis}").float()
                if i in SAM_GLOBAL:
                    r = F.interpolate(r.reshape(1, r.shape[0], -1).permute(0, 2, 1),
                                      size=2 * GRID - 1, mode="linear").reshape(-1, 2 * GRID - 1).permute(1, 0)
                pack.add(s + "rel" + axis, r.contiguous().numpy(), "F32")
            pack.add(s + "fc1.w", t(b + "mlp.lin1.weight").float().numpy(), "F16")
            pack.add(s + "fc1.b", t(b + "mlp.lin1.bias").float().numpy(), "F32")
            pack.add(s + "fc2.w", t(b + "mlp.lin2.weight").float().numpy(), "F16")
            pack.add(s + "fc2.b", t(b + "mlp.lin2.bias").float().numpy(), "F32")
        pack.add("sam.neck0.w", t(p + "neck.0.weight").float().reshape(256, 768).numpy(), "F16")
        pack.add("sam.neck1.w", t(p + "neck.1.weight").float().numpy(), "F32")
        pack.add("sam.neck1.b", t(p + "neck.1.bias").float().numpy(), "F32")
        pack.add("sam.neck2.w", conv3x3_im2col(t(p + "neck.2.weight").float()).numpy(), "F16")
        pack.add("sam.neck3.w", t(p + "neck.3.weight").float().numpy(), "F32")
        pack.add("sam.neck3.b", t(p + "neck.3.bias").float().numpy(), "F32")
        pack.add("sam.net2.w", conv3x3_im2col(t(p + "net_2.weight").float()).numpy(), "F16")
        pack.add("sam.net3.w", conv3x3_im2col(t(p + "net_3.weight").float()).numpy(), "F16")

        # ---- CLIP-L on SAM features ----
        p = "model.vision_model."
        pack.add("clip.cls", t(p + "embeddings.class_embedding").float().numpy(), "F32")
        pe = t(p + "embeddings.position_embedding.weight").float()
        old = pe[1:].view(1, 16, 16, 1024).permute(0, 3, 1, 2)
        new = F.interpolate(old, size=(CLIP_GRID, CLIP_GRID), mode="bicubic", antialias=True, align_corners=False)
        new = new.permute(0, 2, 3, 1).reshape(CLIP_GRID * CLIP_GRID, 1024)
        pack.add("clip.pos", torch.cat([pe[:1], new], 0).numpy(), "F16")
        pack.add("clip.pre.w", t(p + "pre_layrnorm.weight").float().numpy(), "F32")
        pack.add("clip.pre.b", t(p + "pre_layrnorm.bias").float().numpy(), "F32")
        for i in range(24):
            b = f"{p}transformer.layers.{i}."
            s = f"clip.{i}."
            for a, n in (("ln1", "layer_norm1"), ("ln2", "layer_norm2")):
                pack.add(s + a + ".w", t(b + n + ".weight").float().numpy(), "F32")
                pack.add(s + a + ".b", t(b + n + ".bias").float().numpy(), "F32")
            pack.add(s + "qkv.w", t(b + "self_attn.qkv_proj.weight").float().numpy(), "F16")
            pack.add(s + "qkv.b", t(b + "self_attn.qkv_proj.bias").float().numpy(), "F32")
            pack.add(s + "out.w", t(b + "self_attn.out_proj.weight").float().numpy(), "F16")
            pack.add(s + "out.b", t(b + "self_attn.out_proj.bias").float().numpy(), "F32")
            pack.add(s + "fc1.w", t(b + "mlp.fc1.weight").float().numpy(), "F16")
            pack.add(s + "fc1.b", t(b + "mlp.fc1.bias").float().numpy(), "F32")
            pack.add(s + "fc2.w", t(b + "mlp.fc2.weight").float().numpy(), "F16")
            pack.add(s + "fc2.b", t(b + "mlp.fc2.bias").float().numpy(), "F32")
        pack.add("proj.w", t("model.projector.layers.weight").float().numpy(), "F16")
        pack.add("proj.b", t("model.projector.layers.bias").float().numpy(), "F32")
        pack.add("newline", t("model.image_newline").float().numpy(), "F32")
        pack.add("viewsep", t("model.view_seperator").float().numpy(), "F32")

        # ---- DeepSeek-V2 language model ----
        matrix("lm.embed", t("model.embed_tokens.weight"))
        for l in range(config["num_hidden_layers"]):
            b = f"model.layers.{l}."
            s = f"lm.{l}."
            pack.add(s + "ln1", t(b + "input_layernorm.weight").float().numpy(), "F32")
            pack.add(s + "ln2", t(b + "post_attention_layernorm.weight").float().numpy(), "F32")
            qkv = torch.cat([t(b + "self_attn.q_proj.weight"), t(b + "self_attn.k_proj.weight"),
                             t(b + "self_attn.v_proj.weight")], 0)
            matrix(s + "qkv", qkv)
            matrix(s + "o", t(b + "self_attn.o_proj.weight"))
            if l < config["first_k_dense_replace"]:
                matrix(s + "gate_up", interleave_rows(t(b + "mlp.gate_proj.weight"), t(b + "mlp.up_proj.weight")))
                matrix(s + "down", t(b + "mlp.down_proj.weight"))
                continue
            pack.add(s + "router", t(b + "mlp.gate.weight").float().numpy(), "F32")
            n_exp = config["n_routed_experts"]
            gate_up = torch.stack([interleave_rows(t(f"{b}mlp.experts.{e}.gate_proj.weight"),
                                                   t(f"{b}mlp.experts.{e}.up_proj.weight")) for e in range(n_exp)])
            down = torch.stack([t(f"{b}mlp.experts.{e}.down_proj.weight") for e in range(n_exp)])
            expert_matrix(s + "experts.gate_up", gate_up.reshape(-1, gate_up.shape[-1]))
            expert_matrix(s + "experts.down", down.reshape(-1, down.shape[-1]))
            matrix(s + "shared.gate_up", interleave_rows(t(b + "mlp.shared_experts.gate_proj.weight"),
                                                         t(b + "mlp.shared_experts.up_proj.weight")))
            matrix(s + "shared.down", t(b + "mlp.shared_experts.down_proj.weight"))
        pack.add("lm.norm", t("model.norm.weight").float().numpy(), "F32")
        matrix("lm.head", t("lm_head.weight"))

    total = pack.write(out / f"weights-{args.lane}.safetensors",
                       {"format": "unlimited-svg-metal", "lane": args.lane, "version": "1"})
    if "q8" in stats:
        e = np.array(stats["q8"])
        print(f"q8 relative error: mean {e.mean():.5f} max {e.max():.5f} over {len(e)} matrices")
    print(f"wrote {out / f'weights-{args.lane}.safetensors'}: {total} bytes, {len(pack.items)} tensors")

    write_vocab(hf, out / "vocab.bin", config["vocab_size"])
    write_generation(hf, out / "generation.json")


def write_vocab(hf, path, vocab_size):
    """id -> bytes: u32 count, u32 offsets[count + 1], bytes. Byte-level BPE pieces map back to
    bytes through the GPT-2 table; added tokens decode to their literal content."""
    tok = json.loads((hf / "tokenizer.json").read_text())
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_decoder = {chr(c): b for b, c in zip(bs, cs)}
    pieces = [b""] * vocab_size
    for piece, i in tok["model"]["vocab"].items():
        # Pieces outside the byte alphabet are special tokens; added_tokens below gives their text.
        pieces[i] = (bytes(byte_decoder[c] for c in piece) if all(c in byte_decoder for c in piece)
                     else piece.encode("utf-8"))
    for added in tok["added_tokens"]:
        pieces[added["id"]] = added["content"].encode("utf-8")
    offsets = [0]
    for p in pieces:
        offsets.append(offsets[-1] + len(p))
    with open(path, "wb") as f:
        f.write(struct.pack("<I", vocab_size))
        f.write(struct.pack(f"<{vocab_size + 1}I", *offsets))
        f.write(b"".join(pieces))


def write_generation(hf, path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(hf), trust_remote_code=True)
    after = tokenizer.encode(" SVG:", add_special_tokens=False)
    card = {
        "model": "unlimited-svg",
        "source": "baidu/Unlimited-SVG",
        "image_size": 2048,
        "pad_rgb": [127, 127, 127],
        "normalize": {"mean": 0.5, "std": 0.5},
        "prompt": {"bos": 0, "before": [], "image_token": 128815, "image_grid": 32, "after": after},
        "eos": 1,
        "context": 32768,
        "max_new_tokens": 30000,
        "temperature": {"graphics": 0.0, "photos": 0.5},
        "top_k": 50,
        "svg_canvas": 1024,
    }
    Path(path).write_text(json.dumps(card, indent=2) + "\n")


if __name__ == "__main__":
    main()
