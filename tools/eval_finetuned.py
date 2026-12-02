"""Score a trained LoRA adapter on the held-out days, exactly like the baselines.

    tools/.venv-train/Scripts/python.exe tools/eval_finetuned.py --run runs/r16
    tools/.venv-train/Scripts/python.exe tools/eval_finetuned.py --run runs/r16 --limit 8   # smoke test
    tools/.venv-train/Scripts/python.exe tools/eval_finetuned.py --run runs/r16 --guard     # numbers hard-blocked

The fine-tuned model gets the SAME prompt it was trained on (nano/prompt.py, at
the version in the run's config.json; no few-shot examples: those are in the
weights now). Greedy decoding, so a rerun gives the same notes. Writes
<run>/holdout_notes.jsonl and holdout_summary.json, then prints a side-by-side
with every baseline in data/baseline/v2-*. --guard decodes with tools/numguard.py
(no number that is not in the input can be written) and writes *_guard files;
the summary also counts how many notes the ship gate (nano/guard.gate) would
replace with the plain fallback note.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nano.evaluate import score  # noqa: E402
from nano.splits import TEST  # noqa: E402
from nano.prompt import PROMPT_VERSION, messages  # noqa: E402

HOLDOUT = TEST   # nano/splits.py
BASE = "C:/dev/models/Qwen2.5-1.5B-Instruct"
SHOW = ["pass_all_checks_pct", "grounded_notes_pct", "ungrounded_per_100_figures", "format_ok_pct",
        "covers_every_raising_reason_pct", "seconds_per_note_median"]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.exists() else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="runs/<name> from train_lora.py")
    ap.add_argument("--adapter", default="adapter_best")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--guard", action="store_true", help="hard-block numbers that are not in the input")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto",
                    help="compute type; auto = bf16 on Ampere or newer, fp16 on older cards (Colab T4)")
    a = ap.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    cfg = run / "config.json"
    version = json.loads(cfg.read_text())["prompt_version"] if cfg.exists() else PROMPT_VERSION
    held = sorted((e for e in read_jsonl(ROOT / "data" / "inputs.jsonl")
                   if HOLDOUT[0] <= e["input"]["date"] <= HOLDOUT[1]),
                  key=lambda e: (e["input"]["date"], e["input"]["bike"]))[: a.limit]
    tok = AutoTokenizer.from_pretrained(a.base, padding_side="left")
    cdt = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.dtype) or (
        torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        a.base, device_map={"": 0}, dtype=cdt,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=cdt,
                                               bnb_4bit_use_double_quant=True))
    model = PeftModel.from_pretrained(model, str(run / a.adapter)).eval()

    rows, t_all, blocked = [], time.time(), 0
    for i in range(0, len(held), a.batch):
        chunk = held[i:i + a.batch]
        prompts = [tok.apply_chat_template(messages(e["input"], version=version), tokenize=False, add_generation_prompt=True)
                   for e in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        t0 = time.time()
        extra = {}
        if a.guard:
            from tools.numguard import NumberGuard
            guard = NumberGuard(tok, [e["input"] for e in chunk], enc["input_ids"].shape[1])
            extra["logits_processor"] = [guard]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id, **extra)
        blocked += guard.blocked if a.guard else 0
        dt = (time.time() - t0) / len(chunk)
        for e, seq in zip(chunk, out):
            new = seq[enc["input_ids"].shape[1]:]
            text = tok.decode(new, skip_special_tokens=True).strip()
            rows.append({"id": e["id"], "input": e["input"], "note": text, "seconds": round(dt, 3),
                         "completion_tokens": int((new != tok.pad_token_id).sum()),
                         "model": f"{Path(a.base).name}+{run.name}/{a.adapter}" + ("+guard" if a.guard else ""),
                         "prompt_version": version, "examples": 0})
        print(f"{min(i + a.batch, len(held))}/{len(held)}  {dt:.2f}s/note  elapsed {time.time() - t_all:.0f}s", flush=True)

    tag = ("_guard" if a.guard else "") + ("" if not a.limit else f"_limit{a.limit}")
    (run / f"holdout_notes{tag}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = score(rows)
    summary["guard_blocked_tokens"] = blocked if a.guard else None
    (run / f"holdout_summary{tag}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    cols = {f"fine-tuned {run.name}{'+guard' if a.guard else ''}": summary}
    for d in sorted((ROOT / "data" / "baseline").glob("v2-*")):
        if (d / "summary.json").exists():
            cols[d.name.replace("v2-qwen2.5-", "untuned ")] = json.loads((d / "summary.json").read_text())
    print("\n" + "measure".ljust(36) + "".join(k[:24].rjust(26) for k in cols))
    for m in SHOW:
        print(m.ljust(36) + "".join(str(c.get(m, "-")).rjust(26) for c in cols.values()))
    print("\nformat problems:", summary["format_problems"])
    print("most missed reasons:", summary["most_missed_reasons"])
    print(f"ship gate: {summary['gate_fallbacks']} of {len(rows)} notes would be replaced by the fallback"
          + (f"; guard blocked {blocked} token choices" if a.guard else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
