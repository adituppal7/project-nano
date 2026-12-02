"""Pack what the Colab notebook needs into one zip: code, corpus, held-out inputs.

    python tools/make_colab_bundle.py          # -> data/colab/nano_colab.zip

What leaves the laptop, so you can decide before uploading it: the training and
validation pairs (bike-day facts + notes), the held-out days' inputs, and the
baseline summaries. Bikes appear by fleet ID, riders only as a 10-character
hash; there are no names, phones or emails anywhere in data/. No credentials.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nano.splits import TEST  # noqa: E402

HOLDOUT = TEST   # nano/splits.py
CODE = ["nano/__init__.py", "nano/features.py", "nano/grounding.py", "nano/prompt.py", "nano/evaluate.py",
        "nano/describe.py", "nano/guard.py", "nano/splits.py", "tools/train_lora.py", "tools/eval_finetuned.py",
        "tools/numguard.py", "tools/compare_runs.py"]


def main() -> int:
    out = ROOT / "data" / "colab" / "nano_colab.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    held = [ln for ln in (ROOT / "data" / "inputs.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip() and HOLDOUT[0] <= json.loads(ln)["input"]["date"] <= HOLDOUT[1]]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in CODE:
            z.write(ROOT / f, f"project-nano/{f}")
        for f in ("data/corpus/train.jsonl", "data/corpus/val.jsonl"):
            z.write(ROOT / f, f"project-nano/{f}")
        z.writestr("project-nano/data/inputs.jsonl", "\n".join(held) + "\n")
        for d in sorted((ROOT / "data" / "baseline").glob("v2-*")):
            for name in ("summary.json", "notes.jsonl"):
                if (d / name).exists():
                    z.write(d / name, f"project-nano/data/baseline/{d.name}/{name}")
        for d in sorted((ROOT / "runs").iterdir()):     # the 1.5B runs, so the table compares 3B vs 1.5B
            for name in ("config.json", "holdout_notes.jsonl", "holdout_notes_guard.jsonl"):
                if d.is_dir() and (d / name).exists():
                    z.write(d / name, f"project-nano/runs/{d.name}/{name}")
    print(f"{out}  {out.stat().st_size / 1e6:.1f} MB  ({len(held)} held-out inputs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
