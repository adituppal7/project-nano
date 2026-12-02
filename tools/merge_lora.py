"""Merge a LoRA adapter into its base model's weights, one tensor at a time.

    tools/.venv-train/Scripts/python.exe tools/merge_lora.py \
        --base C:/dev/models/Qwen2.5-3B-Instruct --adapter runs/3b-v2up2-seed1/adapter_best \
        --out C:/dev/models/nano-3b-v2up2-seed1-merged

This is all that "merging" is. For every weight matrix that got a LoRA pair:

    W_merged = W + (alpha / r) * B @ A

W is the frozen base matrix (out x in), A is r x in, B is out x r, so B @ A has
W's shape. After this the adapter is gone: the model is an ordinary model whose
weights already contain the fine-tune, and it can be compressed (quantised) as
one piece. Compressing the merged weights avoids the mismatch of training an
adapter against one 4-bit rounding of the base (bitsandbytes NF4) and serving it
on another (llama.cpp Q4_K_M).

Works tensor by tensor and writes ~1 GB shards, so it needs about 1-2 GB of RAM
rather than the 6+ GB of loading the whole model. Prints how much each kind of
matrix moved: the fine-tune is a small nudge on top of the base.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

COPY = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.json", "merges.txt", "LICENSE"]
SHARD_BYTES = 1 << 30


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="Hugging Face model folder (safetensors + index)")
    ap.add_argument("--adapter", required=True, help="PEFT adapter folder (adapter_config.json + safetensors)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    base, out = Path(a.base), Path(a.out)
    cfg = json.loads((Path(a.adapter) / "adapter_config.json").read_text())
    assert not cfg.get("use_dora") and not cfg.get("fan_in_fan_out"), "plain LoRA only"
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / (r ** 0.5 if cfg.get("use_rslora") else r)
    lora = load_file(str(Path(a.adapter) / "adapter_model.safetensors"))
    pairs = {}                                    # base tensor name -> (A, B)
    for k in lora:
        if ".lora_A." in k:
            name = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")
            pairs[name] = (lora[k], lora[k.replace(".lora_A.", ".lora_B.")])
    print(f"adapter   {len(pairs)} LoRA pairs, rank {r}, alpha {alpha}, scale alpha/r = {scale}")

    out.mkdir(parents=True, exist_ok=True)
    idx = base / "model.safetensors.index.json"
    shards = (sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists()
              else ["model.safetensors"])                       # small models ship as one file
    new_map, buf, size, n_out, used = {}, {}, 0, 0, set()
    moved = defaultdict(list)                     # matrix kind -> relative change |dW| / |W|

    def flush():
        nonlocal buf, size, n_out
        if buf:
            n_out += 1
            fname = f"model-{n_out:05d}.safetensors"
            save_file(buf, str(out / fname), metadata={"format": "pt"})
            new_map.update({k: fname for k in buf})
            buf, size = {}, 0

    for shard in shards:
        with safe_open(str(base / shard), framework="pt") as f:
            for name in f.keys():
                w = f.get_tensor(name)
                if name in pairs:
                    A, B = pairs[name]
                    delta = scale * (B.float() @ A.float())
                    assert delta.shape == w.shape, (name, delta.shape, w.shape)
                    moved[name.split(".")[-2]].append(float(delta.norm() / w.float().norm()))
                    w = (w.float() + delta).to(w.dtype)
                    used.add(name)
                buf[name] = w.contiguous()
                size += w.numel() * w.element_size()
                if size >= SHARD_BYTES:
                    flush()
    flush()
    missing = set(pairs) - used
    assert not missing, f"LoRA pairs with no base tensor: {sorted(missing)[:3]}"
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": sum((out / v).stat().st_size for v in set(new_map.values()))},
         "weight_map": new_map}, indent=1))
    for c in COPY:
        if (base / c).exists():
            shutil.copy2(base / c, out / c)

    print(f"merged    {len(used)} matrices into {n_out} shards in {out}")
    print("how far the fine-tune moved each kind of matrix (|B@A * scale| / |W|, mean over layers):")
    for kind, v in sorted(moved.items()):
        print(f"  {kind:10s} {100 * sum(v) / len(v):.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
