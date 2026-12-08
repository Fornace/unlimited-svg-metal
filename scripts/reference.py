"""PyTorch reference for the released checkpoint, run through Baidu's own modeling code.

Writes the prepared 2048 input, the prompt ids, the vision-stage outputs, the prefill logits and
the first greedy tokens to one .npz, which tools/parity compares against the Metal runtime.

    .venv/bin/python scripts/reference.py IMAGE OUT.npz --model DIR [--tokens 64] [--device cpu]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


def flatten_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare(path):
    """The README's preparation: EXIF orientation, alpha over white, fit 2048 on gray 127."""
    with Image.open(path) as image:
        return ImageOps.pad(flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
                            method=Image.Resampling.BICUBIC, color=(127, 127, 127))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = ap.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    # The released code moves masks with .cuda(); route those to the chosen device.
    torch.Tensor.cuda = lambda self, *a, **k: self.to(device)

    sys.path.insert(0, args.model)
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    # The released file carries no safetensors metadata, so transformers needs the state dict.
    from safetensors.torch import load_file
    weights = next(Path(args.model).glob("model*.safetensors"))
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, use_safetensors=True,
                                      torch_dtype=dtype, attn_implementation="eager",
                                      low_cpu_mem_usage=False,
                                      state_dict=load_file(weights)).eval().to(device)
    mod = sys.modules[type(model).__module__]

    prepared = prepare(args.image)
    pixels = np.asarray(prepared, dtype=np.uint8)

    # Prompt ids exactly as infer() builds them for crop_mode=False, image_size=2048.
    conversation = [{"role": "<|User|>", "content": "<image> SVG:", "images": [args.image]},
                    {"role": "<|Assistant|>", "content": ""}]
    prompt = mod.format_messages(conversations=conversation, sft_format="plain", system_prompt="")
    splits = prompt.split("<image>")
    assert len(splits) == 2, prompt
    image_token_id = 128815
    num_queries = 32
    image_ids = ([image_token_id] * num_queries + [image_token_id]) * num_queries + [image_token_id]
    before = mod.text_encode(tokenizer, splits[0], bos=False, eos=False)
    after = mod.text_encode(tokenizer, splits[1], bos=False, eos=False)
    ids = [0] + before + image_ids + after
    mask = [False] * (1 + len(before)) + [True] * len(image_ids) + [False] * len(after)

    transform = mod.BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
    image_ori = transform(prepared).to(dtype).unsqueeze(0).to(device)
    crops = torch.zeros((1, 3, 2048, 2048), dtype=dtype, device=device)

    captured = {}
    inner = model.model
    def keep(name):
        def hook(_m, _i, out):
            captured[name] = out.detach().float().cpu().numpy()
        return hook
    inner.sam_model.register_forward_hook(keep("sam"))
    inner.vision_model.register_forward_hook(keep("clip"))
    inner.projector.register_forward_hook(keep("projector"))

    input_ids = torch.tensor([ids], device=device)
    seq_mask = torch.tensor([mask], device=device)
    spatial = torch.tensor([[1, 1]], dtype=torch.long)
    tokens, step_logits = [], []
    with torch.inference_mode():
        out = model(input_ids=input_ids, images=[(crops, image_ori)], images_seq_mask=seq_mask,
                    images_spatial_crop=spatial, use_cache=True, return_dict=True)
        prefill_logits = out.logits[0, -1].float().cpu().numpy()
        past = out.past_key_values
        logits = out.logits[0, -1]
        for _ in range(args.tokens):
            token = int(torch.argmax(logits.float()))
            tokens.append(token)
            if token == tokenizer.eos_token_id:
                break
            out = model(input_ids=torch.tensor([[token]], device=device), past_key_values=past,
                        use_cache=True, return_dict=True)
            past = out.past_key_values
            logits = out.logits[0, -1]
            step_logits.append(logits.float().cpu().numpy())

    text = tokenizer.decode(tokens)
    np.savez_compressed(
        args.out, pixels=pixels, ids=np.array(ids, dtype=np.int32), sam=captured["sam"],
        clip=captured["clip"], projector=captured["projector"], prefill_logits=prefill_logits,
        tokens=np.array(tokens, dtype=np.int32), step_logits=np.array(step_logits, dtype=np.float32),
        dtype=args.dtype)
    print(f"prompt {len(ids)} ids ({len(before)} before, {len(after)} after: {after}); "
          f"{len(tokens)} tokens: {text[:200]!r}")


if __name__ == "__main__":
    main()
