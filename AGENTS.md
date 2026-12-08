# unlimited-svg-metal agent guide

Read [README.md](README.md) first.

## Homes

| What | Where |
|---|---|
| Code | `~/works/repos/unlimited-svg-metal`, private `github.com/Fornace/unlimited-svg-metal`, main |
| Upstream checkpoint and code | `~/works/artifacts/unlimited-svg/hf/baidu-Unlimited-SVG` |
| Converted lanes | `~/works/artifacts/unlimited-svg/packs/` (`weights-{f16,q8,q4e}.safetensors`, `vocab.bin`, `generation.json`) |
| FP32 references and test pictures | `~/works/artifacts/unlimited-svg/reference/`, `~/works/artifacts/unlimited-svg/testset/` |
| Installed release | `~/Models/unlimited-svg-current`, registry entry `unlimited-svg` in `~/works/repos/fornace-models` |
| Consumer | Imagineer's SVG action (`Sources/ImagineerApp/MacResultVectorService.swift`) |

## Rules

- GPU runs take `/tmp/fornace-gpu.lock` (`/usr/bin/lockf -k -t 3600 /tmp/fornace-gpu.lock nice -n 15 ...`).
- Parity is judged against `scripts/reference.py` FP32 dumps with `scripts/parity.py`; a kernel change
  that moves greedy tokens on the reference pictures needs a reason.
- Weights never go in Git. No hashing in the runtime.
