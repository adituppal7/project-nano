"""LoRA fine-tune of Qwen2.5-1.5B-Instruct on the bike-note corpus, written as a plain loop.

    tools/.venv-train/Scripts/python.exe tools/train_lora.py --name r16 --dry-run   # data + params only
    tools/.venv-train/Scripts/python.exe tools/train_lora.py --name r16             # train

No Trainer class on purpose: every step the brief talks about is visible here.

  1. Load the base model with its weights compressed to 4 bits (QLoRA) and FROZEN.
  2. Wrap chosen weight matrices with LoRA: W stays fixed, a small A (r x in) and
     B (out x r) are added beside it, output = W x + (alpha / r) * B A x.
     Only A and B are trained. B starts at zero, so step 0 is exactly the base model.
  3. Each example = the fixed prompt (nano/prompt.py, no few-shot examples) + the
     note. The loss is computed on the NOTE tokens only (prompt labels = -100):
     we teach the model to write notes, not to recite inputs.
  4. Loss = cross-entropy = average "surprise" (-log p) at each correct note token.
     loss.backward() computes how each A/B number should move to lower it;
     the optimiser (AdamW) moves them by about the learning rate.
  5. Every --eval-every steps, the same loss is measured on the validation days
     (never trained on). Train loss falling while validation loss rises = overfitting.

Writes runs/<name>/: config.json, log.csv, loss.svg, adapter_best/, adapter_final/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nano.prompt import PROMPT_VERSION, VERSIONS, messages  # noqa: E402

BASE = "C:/dev/models/Qwen2.5-1.5B-Instruct"
TARGETS = {
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def encode(tok, row: dict, max_len: int, version: str = PROMPT_VERSION):
    """Token ids for prompt + note, and labels that ignore the prompt (-100)."""
    msgs = messages(row["input"], version=version)
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": row["note"].strip()}],
                                   tokenize=False)
    assert full.startswith(prompt), "chat template changed the prompt part"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    f_ids = f_ids[: len(f_ids) - (1 if full.endswith("\n") else 0)]  # drop the trailing newline token
    if len(f_ids) > max_len:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels, "prompt_len": len(p_ids)}


def collate(batch, pad_id):
    """Pad on the LEFT, so every example's note ends at the same final positions."""
    import torch
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, n - k:] = torch.tensor(b["input_ids"])
        lab[i, n - k:] = torch.tensor(b["labels"])
        att[i, n - k:] = 1
    pos = (att.cumsum(-1) - 1).clamp(min=0)   # real tokens start at position 0, as at inference
    return ids, lab, att, pos


def note_loss(model, ids, lab, att, pos, dtype=None):
    """Cross-entropy over the note tokens only, without scoring the whole prompt.

    The output layer scores all 151,936 vocabulary entries at every position it
    is asked about. Asking only for the last `keep` positions (where the notes
    are, thanks to left padding) cuts that memory by ~7x on a 4 GB card.
    Returns (summed loss, number of note tokens).
    """
    import torch
    keep = int((lab != -100).sum(-1).max()) + 1
    with torch.autocast("cuda", dtype=dtype or torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=keep).logits
    # logits[:, i] predicts the token after kept position i: targets are the last keep-1 labels
    target = lab[:, -keep + 1:]
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                             target.reshape(-1), ignore_index=-100, reduction="sum")
    return loss, int((target != -100).sum())


def loss_svg(rows: list[dict], path: Path) -> None:
    """A dependency-free line chart of train and validation loss against step."""
    tr = [(r["step"], r["train_loss"]) for r in rows if r["train_loss"] != ""]
    va = [(r["step"], r["val_loss"]) for r in rows if r["val_loss"] != ""]
    pts = tr + va
    if not pts:
        return
    W, H, L, B = 640, 300, 50, 30
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = 0, max(xs) or 1, 0, max(ys) * 1.05
    sx = lambda x: L + (x - x0) / (x1 - x0) * (W - L - 20)
    sy = lambda y: H - B - (y - y0) / (y1 - y0) * (H - B - 20)
    line = lambda ps: " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in ps)
    ticks = "".join(f'<text x="{L - 6}" y="{sy(v):.0f}" text-anchor="end" font-size="11" fill="#666">{v:.2f}</text>'
                    f'<line x1="{L}" x2="{W - 20}" y1="{sy(v):.0f}" y2="{sy(v):.0f}" stroke="#eee"/>'
                    for v in [y1 * k / 4 for k in range(5)])
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Arial">'
        f'<rect width="100%" height="100%" fill="white"/>{ticks}'
        f'<polyline fill="none" stroke="#378ADD" stroke-width="1.5" points="{line(tr)}"/>'
        f'<polyline fill="none" stroke="#D85A30" stroke-width="2" points="{line(va)}"/>'
        f'<text x="{L}" y="14" font-size="12" fill="#378ADD">train loss</text>'
        f'<text x="{L + 90}" y="14" font-size="12" fill="#D85A30">validation loss</text>'
        f'<text x="{W - 20}" y="{H - 8}" text-anchor="end" font-size="11" fill="#666">optimizer step</text>'
        f'</svg>', encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True, help="run name, output in runs/<name>")
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank r: width of the A/B bottleneck")
    ap.add_argument("--alpha", type=int, default=32, help="LoRA alpha: the update is scaled by alpha/r")
    ap.add_argument("--dropout", type=float, default=0.05, help="dropout on the LoRA path (regularisation)")
    ap.add_argument("--targets", choices=TARGETS, default="all", help="which weight matrices get LoRA")
    ap.add_argument("--lr", type=float, default=2e-4, help="peak learning rate (size of each nudge)")
    ap.add_argument("--epochs", type=float, default=3, help="passes over the training set")
    ap.add_argument("--batch", type=int, default=4, help="examples per forward pass (GPU memory)")
    ap.add_argument("--grad-accum", type=int, default=4, help="forward passes per optimizer step")
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps to ramp the lr up")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=10, help="optimizer steps between validation runs")
    ap.add_argument("--upsample-attention", type=int, default=1,
                    help="repeat each attention example this many times in an epoch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", choices=VERSIONS, default=PROMPT_VERSION,
                    help="how the input is laid out for the model (nano/prompt.py)")
    ap.add_argument("--base", default=BASE, help="local folder or Hugging Face id (Qwen/Qwen2.5-3B-Instruct)")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto",
                    help="compute type; auto = bf16 on Ampere or newer (this laptop), fp16 + loss "
                         "scaling on older cards (Colab's free T4 has no fast bf16)")
    ap.add_argument("--dry-run", action="store_true", help="tokenise and count, do not load weights or train")
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoTokenizer
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    train_rows = read_jsonl(ROOT / "data" / "corpus" / "train.jsonl")
    val_rows = read_jsonl(ROOT / "data" / "corpus" / "val.jsonl")
    train = [e for r in train_rows for e in [encode(tok, r, a.max_len, a.prompt)] if e]
    val = [e for r in val_rows for e in [encode(tok, r, a.max_len, a.prompt)] if e]
    ups = [encode(tok, r, a.max_len, a.prompt) for r in train_rows if r["input"]["status"] == "attention"]
    train += [e for e in ups for _ in range(a.upsample_attention - 1) if e]
    lens = sorted(len(e["input_ids"]) for e in train)
    note_toks = sum(sum(1 for t in e["labels"] if t != -100) for e in train)
    steps_per_epoch = math.ceil(len(train) / (a.batch * a.grad_accum))
    total_steps = math.ceil(steps_per_epoch * a.epochs)
    print(f"data      train {len(train)} examples (from {len(train_rows)}), val {len(val)}")
    print(f"tokens    per example: median {lens[len(lens) // 2]}, max {lens[-1]}; "
          f"note tokens learned from per epoch: {note_toks}")
    print(f"schedule  {a.batch} x {a.grad_accum} = {a.batch * a.grad_accum} examples per optimizer step, "
          f"{steps_per_epoch} steps per epoch, {total_steps} steps total")
    if a.dry_run:
        return 0

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    # 1. base model, 4-bit, frozen
    t0 = time.time()
    cdt = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.dtype) or (
        torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
    # fp16 has a small range: tiny gradients round to zero. The scaler multiplies the loss
    # up before backward() and divides the gradients back down before the optimiser step.
    scaler = torch.amp.GradScaler("cuda", enabled=cdt == torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        a.base, device_map={"": 0}, dtype=cdt,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=cdt,
                                               bnb_4bit_use_double_quant=True))
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    n_base = sum(p.numel() for p in model.parameters())

    # 2. LoRA beside the chosen matrices
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                             target_modules=TARGETS[a.targets], task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    q = model.base_model.model.model.layers[0].self_attn.q_proj
    print(f"model     loaded in {time.time() - t0:.0f}s on {torch.cuda.get_device_name(0)}, compute {cdt}; "
          f"GPU memory {torch.cuda.memory_allocated() / 2**30:.2f} GB")
    print(f"params    base (frozen, 4-bit packed) {n_base:,} | LoRA trainable {n_train:,} "
          f"({100 * n_train / (n_base + n_train):.2f}%)")
    print(f"example   layer 0 q_proj: W {tuple(q.base_layer.weight.shape)} frozen (packed 4-bit) | "
          f"A {tuple(q.lora_A['default'].weight.shape)} + B {tuple(q.lora_B['default'].weight.shape)} trained, "
          f"scale alpha/r = {a.alpha / a.rank}")

    # 3-4. optimiser and schedule
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
    warm = max(1, int(a.warmup * total_steps))
    lr_at = lambda s: a.lr * (s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))

    @torch.no_grad()
    def val_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        for i in range(0, len(val), a.batch):
            batch = (t.cuda() for t in collate(val[i:i + a.batch], tok.pad_token_id))
            s_, k = note_loss(model, *batch, dtype=cdt)
            tot += s_.item()
            n += k
        model.train()
        return tot / n

    log = []
    best = float("inf")
    v0 = val_loss()
    print(f"step 0    val loss {v0:.4f}  (the untrained adapter: this is the base model's own score)")
    log.append({"step": 0, "epoch": 0, "train_loss": "", "val_loss": round(v0, 4), "lr": 0, "seconds": 0})
    model.train()
    t_start = time.time()
    order = []
    step = 0
    while step < total_steps:
        if not order:
            order = list(range(len(train)))
            random.shuffle(order)
        acc_loss, acc_tok = 0.0, 0
        for _ in range(a.grad_accum):
            if not order:
                order = list(range(len(train)))
                random.shuffle(order)
            idx, order = order[: a.batch], order[a.batch:]
            batch = (t.cuda() for t in collate([train[i] for i in idx], tok.pad_token_id))
            s_, k = note_loss(model, *batch, dtype=cdt)
            scaler.scale(s_ / k / a.grad_accum).backward()   # mean loss per note token, averaged over micro-batches
            acc_loss += s_.item()
            acc_tok += k
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        row = {"step": step, "epoch": round(step / steps_per_epoch, 2), "train_loss": round(acc_loss / acc_tok, 4),
               "val_loss": "", "lr": f"{lr_at(step - 1):.2e}", "seconds": round(time.time() - t_start)}
        if step % a.eval_every == 0 or step == total_steps:
            v = val_loss()
            row["val_loss"] = round(v, 4)
            if v < best:
                best = v
                model.save_pretrained(out / "adapter_best")
        log.append(row)
        print(f"step {step:>3}/{total_steps}  epoch {row['epoch']:<5} train {row['train_loss']:.4f}"
              + (f"  val {row['val_loss']:.4f}" if row["val_loss"] != "" else "")
              + f"  lr {row['lr']}  {row['seconds']}s", flush=True)

    model.save_pretrained(out / "adapter_final")
    with (out / "log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    loss_svg(log, out / "loss.svg")
    cfg = {k: v for k, v in vars(a).items()} | {
        "prompt_version": a.prompt, "train_examples": len(train), "val_examples": len(val),
        "compute_dtype": str(cdt).replace("torch.", ""), "gpu": torch.cuda.get_device_name(0),
        "params_base": n_base, "params_trainable": n_train, "total_steps": total_steps,
        "val_loss_start": round(v0, 4), "val_loss_best": round(best, 4),
        "minutes": round((time.time() - t_start) / 60, 1),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"done      {cfg['minutes']} min, peak GPU {cfg['gpu_peak_gb']} GB, val loss {v0:.4f} -> best {best:.4f}")
    print(f"saved     {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
