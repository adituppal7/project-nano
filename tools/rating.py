"""Blind ops rating: sample held-out bike-days, collect three notes each, hide the sources.

    python tools/rating.py sample                  # data/rating/<round>/sample.json (fixed seed)
    python tools/rating.py show                    # the sampled facts, for writing teacher notes
    python tools/rating.py teacher drafts.json     # {id: [why, action]} -> checked teacher notes
    python tools/rating.py build                   # items.json (page) + key.json (sources)
    python tools/rating.py page OUT.html           # tools/rating_page.html with the items embedded
    python tools/rating.py analyze ratings.json    # ratings exported from the page -> results
    python tools/rating.py --round r1 analyze ...  # an earlier round (default: the latest)

The brief's second measure. Raters see the bike-day's facts and notes labelled
A/B/C in a per-day random order; which system wrote which note lives only in
data/rating/<round>/key.json, never on the page. Sources:

  ship      the 3B as served, through the ship gate (nano.guard.gate)
  small     the 1.5B (Q4_K_M base + adapter) as served, through the same gate
  teacher   a note written by the teacher (Claude) from the same facts, the way the
            training notes were written, without seeing either model's note first

Rounds (ROUNDS below): r1 2026-10-13, 2026-09 test days, old rules, ship = 3B
merged Q5_K_M. r2 2026-10-23, the new test days and rules of 2026-10-22, ship =
3B Q4_K_M base + adapter (served best, runs/compare_2026-10-23.md), plus a
stratum of "rent paid, only low km" days to test that rule with ops.

The page shows no bike ID and no rider key: a rater needs the facts, not who it was.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nano.describe import facts_text, reasons_text  # noqa: E402
from nano.grounding import LOW_KM_REASONS, NOTED_ONLY, check_pair  # noqa: E402
from nano.guard import gate  # noqa: E402
from nano.splits import TEST, TEST_2026_09  # noqa: E402


def rent_paid_low_km(i: dict) -> bool:
    """The rule of 2026-10-22 that both models push back on: rent up to date and only low km -> no action."""
    rs = set(i["reasons"])
    return (i.get("rent_overdue_days") or 0) == 0 and bool(rs & LOW_KM_REASONS) and rs - NOTED_ONLY <= LOW_KM_REASONS


ROUNDS = {
    "r1": {"holdout": TEST_2026_09, "seed": 20261013, "title": "Fleet Note Rating",
           "plan": [("attention", 12, None), ("watch", 10, None), ("ok", 8, None)],
           "sources": {"ship": "runs/3b-v2up2-seed1/llamacpp-merged-q5_k_m/notes.jsonl",
                       "small": "runs/v2up2-seed1/llamacpp-lora/notes.jsonl"}},
    "r2": {"holdout": TEST, "seed": 20261023, "title": "Fleet Note Rating 2",
           "plan": [("rent paid, only low km", 4, rent_paid_low_km), ("attention", 10, None),
                    ("watch", 10, None), ("ok", 6, None)],
           "sources": {"ship": "runs/3b-v3up2/llamacpp-lora/notes.jsonl",
                       "small": "runs/v3up2/llamacpp-lora/notes.jsonl"}},
}
LATEST = "r2"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def inputs(holdout: tuple[str, str]) -> dict[str, dict]:
    return {e["id"]: e["input"] for e in read_jsonl(ROOT / "data" / "inputs.jsonl")
            if holdout[0] <= e["input"]["date"] <= holdout[1]}


def sample(rnd: dict, held: dict[str, dict]) -> list[str]:
    """Each stratum in turn: a status, or (when it has a test) the days that pass it. At most 2 days per bike."""
    rng = random.Random(rnd["seed"])
    chosen, per_bike = [], Counter()
    for name, n, test in rnd["plan"]:
        pool = sorted(k for k, v in held.items() if k not in chosen and (test(v) if test else v["status"] == name))
        rng.shuffle(pool)
        got = 0
        for k in pool:
            if got == n:
                break
            if per_bike[held[k]["bike"]] < 2:
                chosen.append(k)
                per_bike[held[k]["bike"]] += 1
                got += 1
    return chosen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["sample", "show", "teacher", "build", "page", "analyze"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--round", choices=ROUNDS, default=LATEST)
    a = ap.parse_args(argv)
    rnd = ROUNDS[a.round]
    OUT = ROOT / "data" / "rating" / a.round
    SOURCES = {s: ROOT / p for s, p in rnd["sources"].items()}
    OUT.mkdir(parents=True, exist_ok=True)
    held = inputs(rnd["holdout"])

    if a.cmd == "sample":
        # sample.json is the record of a round: r1's no longer re-samples the same days, because
        # data/inputs.jsonl was rebuilt on 2026-10-22 and the statuses moved under the new rules
        if (OUT / "sample.json").exists() and a.path != "--overwrite":
            print(f"{OUT / 'sample.json'} exists; `sample --overwrite` to replace it")
            return 1
        ids = sample(rnd, held)
        (OUT / "sample.json").write_text(json.dumps(ids, indent=1), encoding="utf-8")
        print(len(ids), Counter(held[i]["status"] for i in ids),
              f"{sum(rent_paid_low_km(held[i]) for i in ids)} rent paid, only low km")
        return 0

    ids = json.loads((OUT / "sample.json").read_text(encoding="utf-8"))
    if a.cmd == "show":
        for i in ids:
            print(f"### {i}  [{held[i]['status']}]\n{reasons_text(held[i])}\n{facts_text(held[i])}\n"
                  f"over allowance {held[i]['km_over_allowance']}; low-km days {held[i]['low_km_days']}\n")
        return 0

    if a.cmd == "teacher":
        drafts = json.loads(Path(a.path).read_text(encoding="utf-8"))
        notes, bad = {}, 0
        for i in ids:
            why, action = drafts[i]
            note = f"STATUS: {held[i]['status']}\nWHY: {why}\nACTION: {action}"
            rep = check_pair(note, held[i])
            if not rep.ok:
                bad += 1
                print(f"FAIL {i}: " + "; ".join([f'"{m.text}" {m.status}' for m in rep.ungrounded]
                                               + rep.format_problems))
            notes[i] = note
        (OUT / "teacher.json").write_text(json.dumps(notes, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{len(notes) - bad}/{len(notes)} teacher notes pass every check")
        return 1 if bad else 0

    if a.cmd == "build":
        teacher = json.loads((OUT / "teacher.json").read_text(encoding="utf-8"))
        model = {s: {r["id"]: r["note"] for r in read_jsonl(p)} for s, p in SOURCES.items()}
        rng = random.Random(rnd["seed"] + 1)
        items, key = [], {}
        for n, i in enumerate(ids, 1):
            notes = {"teacher": teacher[i]}
            fell_back = {}
            for s in SOURCES:
                shipped, why = gate(model[s][i], held[i])
                notes[s], fell_back[s] = shipped, bool(why)
            order = list(notes)
            rng.shuffle(order)
            item_id = f"d{n:02d}"
            items.append({"item": item_id, "date": held[i]["date"], "status": held[i]["status"],
                          "reasons": reasons_text(held[i]), "facts": facts_text(held[i]),
                          "notes": [{"label": "ABC"[k], "text": notes[s]} for k, s in enumerate(order)]})
            key[item_id] = {"id": i, "order": order, "fallback": fell_back}
        (OUT / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
        (OUT / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
        fb = Counter(s for k in key.values() for s, f in k["fallback"].items() if f)
        print(f"{len(items)} bike-days x 3 notes; gate fallbacks in the sample: {dict(fb) or 'none'}")
        return 0

    if a.cmd == "page":
        items = (OUT / "items.json").read_text(encoding="utf-8")
        html = (ROOT / "tools" / "rating_page.html").read_text(encoding="utf-8")
        safe = json.dumps(json.loads(items), ensure_ascii=False).replace("</", r"<\/")
        html = html.replace("/*__ITEMS__*/", safe).replace("__ROUND__", a.round).replace("__TITLE__", rnd["title"])
        Path(a.path).write_text(html, encoding="utf-8")
        print(f"{a.path}: {len(html) + len(safe):,} chars")
        return 0

    # analyze: the page's db, one doc per rater: {role, verdicts: {item: {A,B,C: send|fix|wrong, best, comment}}}
    key = json.loads((OUT / "key.json").read_text(encoding="utf-8"))
    src = Path(a.path)                 # a folder of per-rater JSON files (ArtifactData out_dir), or one file
    raw = ([json.loads(f.read_text(encoding="utf-8")) for f in sorted(src.rglob("*.json"))] if src.is_dir()
           else json.loads(src.read_text(encoding="utf-8")))
    docs = [d.get("data", d) if isinstance(d, dict) else d for d in (raw if isinstance(raw, list) else [raw])]
    docs = [d for d in docs if any((r or {}).get(l) for r in (d.get("verdicts") or {}).values() for l in "ABC")]
    ratings = [{"rater": f"rater{n + 1} ({d.get('role') or '?'})", "item": item, "verdict":
                {l: r[l] for l in "ABC" if r.get(l)}, "best": r.get("best") if r.get("best") in ("A", "B", "C") else None,
                "comment": r.get("comment")}
               for n, d in enumerate(docs) for item, r in (d.get("verdicts") or {}).items()]
    verdicts = defaultdict(Counter)
    best = Counter()
    by_status = defaultdict(lambda: defaultdict(Counter))
    raters = sorted({r["rater"] for r in ratings})
    for r in ratings:
        k = key[r["item"]]
        status = held[k["id"]]["status"]
        for label, v in (r.get("verdict") or {}).items():
            src = k["order"]["ABC".index(label)]
            verdicts[src][v] += 1
            by_status[status][src][v] += 1
        if r.get("best"):
            best[k["order"]["ABC".index(r["best"])]] += 1
    n_items = len({(r["rater"], r["item"]) for r in ratings})
    print(f"{len(raters)} rater(s) ({', '.join(raters)}), {n_items} rated bike-days\n")
    print("source    send as is   needs a fix   wrong   picked as best")
    for s in ("ship", "small", "teacher"):
        c = verdicts[s]
        t = sum(c.values()) or 1
        print(f"{s:9s} {100 * c['send'] / t:9.0f}%  {100 * c['fix'] / t:11.0f}%  {100 * c['wrong'] / t:5.0f}%"
              f"   {best[s]:>6}")
    print("\nsend as is, by status:")
    for status in ("attention", "watch", "ok"):
        row = "  ".join(f"{s} {by_status[status][s]['send']}/{sum(by_status[status][s].values())}"
                        for s in ("ship", "small", "teacher"))
        print(f"  {status:9s} {row}")
    rule = [r for r in ratings if rent_paid_low_km(held[key[r["item"]]["id"]])]
    if rule:   # every writer says "none" on these days (the gate makes sure), so the verdict is on the rule
        c = Counter(v for r in rule for v in (r.get("verdict") or {}).values())
        print(f"\nrent paid, only low km (ACTION none by rule): {len(rule)} rated days, verdicts {dict(c)}")
        for r in rule:
            if r.get("comment"):
                print(f"  {r['item']}: {r['comment']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
