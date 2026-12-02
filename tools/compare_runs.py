"""Every model so far, side by side on the same held-out days.

    python tools/compare_runs.py                  # print the table
    python tools/compare_runs.py --md runs/compare.md

Re-scores each set of notes with the current nano/evaluate.py, so an older run
and a newer one are always measured with the same ruler. Columns: the untuned
baselines (data/baseline/v2-*), then every runs/<name>/holdout_notes.jsonl.
For a trained run, "changed" lists the settings that differ from r16.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nano.evaluate import score  # noqa: E402
from nano.splits import TEST, TEST_2026_09  # noqa: E402

WINDOWS = {"current": TEST, "2026-09": TEST_2026_09}

REFERENCE = "r16"
SETTINGS = ["rank", "alpha", "dropout", "targets", "lr", "epochs", "batch", "grad_accum", "warmup",
            "upsample_attention", "seed", "prompt_version", "base"]
ROWS = [  # (label, how to read it from the column)
    ("changed vs r16", lambda c, s: c.get("changed", "")),
    ("trainable weights", lambda c, s: f"{c['params_trainable'] / 1e6:.1f}M" if "params_trainable" in c else ""),
    ("optimizer steps", lambda c, s: c.get("total_steps", "")),
    ("train minutes", lambda c, s: c.get("minutes", "")),
    ("val loss: start -> best", lambda c, s: f"{c['val_loss_start']} -> {c['val_loss_best']}" if "val_loss_best" in c else ""),
    ("pass every check %", lambda c, s: s["pass_all_checks_pct"]),
    ("  attention days", lambda c, s: s["pass_by_status"].get("attention", "")),
    ("  watch days", lambda c, s: s["pass_by_status"].get("watch", "")),
    ("  ok days", lambda c, s: s["pass_by_status"].get("ok", "")),
    ("notes with a false claim", lambda c, s: s["false_claim_notes"]),
    ("overspeed mentioned", lambda c, s: s["overspeed_mentioned"]),
    ("overage stated", lambda c, s: s["overage_stated"]),
    ("no invented number %", lambda c, s: s["grounded_notes_pct"]),
    ("  invented figures", lambda c, s: s["ungrounded_figures"]),
    ("ship gate replaces", lambda c, s: s["gate_fallbacks"]),
    ("covers every reason %", lambda c, s: s["covers_every_raising_reason_pct"]),
    ("seconds per note", lambda c, s: s["seconds_per_note_median"]),
]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def in_window(rows: list[dict], window: tuple[str, str]) -> bool:
    """A set of notes belongs to the table only if it was scored on that test window."""
    return bool(rows) and all(window[0] <= r["input"]["date"] <= window[1] for r in rows)


def columns(window: tuple[str, str] = TEST) -> dict[str, tuple[dict, dict]]:
    cols = {}
    for d in sorted((ROOT / "data" / "baseline").glob("v2-*")):
        rows = read_jsonl(d / "notes.jsonl") if (d / "notes.jsonl").exists() else []
        if in_window(rows, window):
            name = "untuned " + d.name.replace("v2-qwen2.5-", "").replace("-fewshot20", "")
            cols[name] = ({}, score(rows))
    ref = ROOT / "runs" / REFERENCE / "config.json"
    ref = json.loads(ref.read_text()) if ref.exists() else {}
    notes = [f for d in (ROOT / "runs").iterdir() if d.is_dir()
             for f in [d / "holdout_notes.jsonl", d / "holdout_notes_guard.jsonl", *sorted(d.glob("llamacpp*/notes.jsonl"))]
             if f.exists()]
    for f in sorted(notes, key=lambda f: (f.parent.name != REFERENCE, f.stat().st_mtime)):
        # runs/<run>/llamacpp*/: the same fine-tune as served, a GGUF in llama.cpp (folder name says how)
        served = f.parent.name if f.parent.name.startswith("llamacpp") else ""
        d, guard = (f.parent.parent if served else f.parent), "guard" in f.name
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        cfg["changed"] = ", ".join([f"{k} {cfg.get(k)}" for k in SETTINGS if ref and cfg.get(k) != ref.get(k)]
                                   + (["number guard"] if guard else [])
                                   + ([f"served in llama.cpp ({served})"] if served else [])) or (
                                   "reference" if d.name == REFERENCE else "-")
        rows = read_jsonl(f)
        if in_window(rows, window):
            cols[d.name + ("+guard" if guard else "") + (f"@{served}" if served else "")] = (cfg, score(rows))
    return cols


def table(cols: dict) -> str:
    head = "| measure | " + " | ".join(cols) + " |"
    rule = "|---|" + "---:|" * len(cols)
    body = ["| " + label + " | " + " | ".join(str(get(c, s)) for c, s in cols.values()) + " |"
            for label, get in ROWS]
    return "\n".join([head, rule, *body])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--md", help="also write the table to this markdown file")
    ap.add_argument("--window", choices=WINDOWS, default="current",
                    help="which test days: current (nano/splits.py TEST) or the 2026-09 window of the first runs")
    a = ap.parse_args(argv)
    out = table(columns(WINDOWS[a.window]))
    print(out)
    if a.md:
        Path(a.md).write_text(out + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
