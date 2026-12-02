"""Baseline: the untuned model, shown the seed notes as examples, on the held-out days.

    <python with llama-cpp-python> tools/baseline.py                 # all held-out days
    <python with llama-cpp-python> tools/baseline.py --limit 5       # smoke test
    <python with llama-cpp-python> tools/baseline.py --score-only    # re-score saved notes

    # a trained model as served: base GGUF + LoRA GGUF, zero-shot, its prompt version
    <python> tools/baseline.py --model C:/dev/models/qwen2.5-3b-instruct-q4_k_m.gguf
        --lora C:/dev/models/nano-3b-v2up2-seed1-lora-f16.gguf --examples none --prompt v2
        --n-ctx 2048 --out runs/3b-v2up2-seed1/llamacpp-lora
    # a merged model: no --lora, the fine-tune is inside the GGUF
    <python> tools/baseline.py --model C:/dev/models/nano-3b-v2up2-seed1-merged-q4_k_m.gguf
        --examples none --prompt v2 --n-ctx 2048 --out runs/3b-v2up2-seed1/llamacpp-merged-q4_k_m

The brief: "Baseline it first. If prompting a 3B model unmodified works, that is
the answer, report it and skip the fine-tune." This is that test, for 1.5B.

Greedy decoding (temperature 0), so a rerun gives the same notes. Resumable:
notes already in <out>/notes.jsonl are skipped. Writes notes.jsonl,
summary.json and report.md to --out.

Runs on any Python with llama-cpp-python (CUDA build for the GPU). On this
machine that is C:/dev/cogniwatt/.venv; the CUDA DLLs must be on PATH before
llama_cpp is imported, which load_cuda() does.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import sysconfig
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nano.evaluate import score, uncovered  # noqa: E402
from nano.splits import TEST  # noqa: E402
from nano.grounding import check_pair  # noqa: E402
from nano.prompt import PROMPT_VERSION, VERSIONS, messages  # noqa: E402

HOLDOUT = TEST   # nano/splits.py


def load_cuda() -> None:
    dirs = glob.glob(os.path.join(sysconfig.get_paths()["purelib"], "nvidia", "*", "bin"))
    os.environ["PATH"] = os.pathsep.join(dirs + [os.environ["PATH"]])
    for d in dirs:
        os.add_dll_directory(d)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def generate(a, todo: list[dict], examples: list[dict], notes_path: Path) -> None:
    load_cuda()
    from llama_cpp import Llama
    llm = Llama(model_path=a.model, lora_path=a.lora, n_ctx=a.n_ctx, n_gpu_layers=a.gpu_layers,
                seed=0, verbose=False)
    t_start = time.perf_counter()
    with notes_path.open("a", encoding="utf-8") as f:
        for k, e in enumerate(todo, 1):
            t0 = time.perf_counter()
            r = llm.create_chat_completion(messages=messages(e["input"], examples, version=a.prompt),
                                           temperature=0.0, max_tokens=a.max_tokens)
            dt = time.perf_counter() - t0
            row = {"id": e["id"], "input": e["input"], "note": r["choices"][0]["message"]["content"].strip(),
                   "seconds": round(dt, 3), "prompt_tokens": r["usage"]["prompt_tokens"],
                   "completion_tokens": r["usage"]["completion_tokens"],
                   "model": Path(a.model).name + (f"+{Path(a.lora).name}" if a.lora else ""),
                   "prompt_version": a.prompt, "examples": len(examples)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if k == 1 or k % 25 == 0 or k == len(todo):
                print(f"{k}/{len(todo)}  {dt:.1f}s  prompt {row['prompt_tokens']} tok  "
                      f"elapsed {time.perf_counter() - t_start:.0f}s", flush=True)


def report(rows: list[dict], summary: dict, out: Path) -> None:
    lines = [f"# Baseline: {rows[0]['model']}, {rows[0]['examples']} examples, prompt {rows[0]['prompt_version']}",
             "", f"{len(rows)} held-out bike-days ({HOLDOUT[0]} .. {HOLDOUT[1]}), greedy decoding.", "",
             "| Measure | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    by_status = defaultdict(list)
    for r in rows:
        by_status[r["input"]["status"]].append(r)
    lines += ["", "## Samples", ""]
    for status in ("attention", "watch", "ok", "no_data"):
        for r in by_status.get(status, [])[:: max(1, len(by_status.get(status, [])) // 4)][:4]:
            rep = check_pair(r["note"], r["input"])
            verdict = "PASS" if rep.ok else "FAIL: " + "; ".join(
                [f'"{m.text}" {m.status}' for m in rep.ungrounded] + rep.format_problems)
            miss = uncovered(r["note"], r["input"])
            lines += [f"**{r['id']}** · {status} · reasons {', '.join(r['input']['reasons']) or '-'}", "",
                      "```", r["note"], "```", f"{verdict}" + (f" · misses {', '.join(miss)}" if miss else ""), ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="C:/dev/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--inputs", default=str(ROOT / "data" / "inputs.jsonl"))
    ap.add_argument("--examples", default=str(ROOT / "data" / "seed_pairs.jsonl"),
                    help="few-shot pairs, or 'none' for zero-shot (a trained model)")
    ap.add_argument("--lora", help="LoRA adapter in GGUF form (convert_lora_to_gguf.py)")
    ap.add_argument("--prompt", choices=VERSIONS, default=PROMPT_VERSION)
    ap.add_argument("--out", default=str(ROOT / "data" / "baseline" / "qwen2.5-1.5b-q4km-fewshot20"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--n-ctx", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--gpu-layers", type=int, default=-1, help="layers on the GPU; -1 = all")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    notes_path = out / "notes.jsonl"
    held = sorted((e for e in read_jsonl(Path(a.inputs)) if HOLDOUT[0] <= e["input"]["date"] <= HOLDOUT[1]),
                  key=lambda e: (e["input"]["date"], e["input"]["bike"]))
    examples = [] if a.examples == "none" else [
        {"input": s["input"], "note": s["note"]} for s in read_jsonl(Path(a.examples))]
    assert not {s["input"]["date"] for s in examples} & {e["input"]["date"] for e in held}, \
        "an example comes from the held-out days"

    if not a.score_only:
        done = {r["id"] for r in read_jsonl(notes_path)}
        todo = [e for e in held if e["id"] not in done][: a.limit]
        print(f"{len(held)} held-out bike-days, {len(done)} done, generating {len(todo)}", flush=True)
        if todo:
            generate(a, todo, examples, notes_path)

    rows = read_jsonl(notes_path)
    summary = score(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    report(rows, summary, out)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
