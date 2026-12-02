"""Training corpus: pick the bike-days, draft notes in batches, check them, assemble.

    python tools/corpus.py plan                  # which bike-days go to train / validation
    python tools/corpus.py batch 3               # compact facts for batch 3 (what the drafter reads)
    python tools/corpus.py add drafts.json       # {"id": ["WHY text", "action"], ...}: checked, stored
    python tools/corpus.py status                # progress
    python tools/corpus.py build                 # data/corpus/train.jsonl + val.jsonl

Splits by date (nano/splits.py): train 2026-08-11 .. 2026-10-07 plus the seed
notes, validation 2026-10-08 .. 10-11, test 2026-10-12 .. 10-21 (no teacher notes).

Every draft goes through nano.grounding.check_pair (numbers, format, ops rules,
claims). Only passing notes reach the corpus. STATUS is copied from the input,
never written by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nano.features import REASONS  # noqa: E402
from nano.grounding import ACTIONS, OVERAGE_MENTION_KM, check_pair  # noqa: E402
from nano.splits import TRAIN, VAL  # noqa: E402

DATA = ROOT / "data"
OUT = DATA / "corpus"
BATCH = 40


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.exists() else []


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def plan() -> dict:
    inputs = {e["id"]: e["input"] for e in read_jsonl(DATA / "inputs.jsonl")}
    seeds = {s["id"] for s in read_jsonl(DATA / "seed_pairs.jsonl")}
    key = lambda i: (inputs[i]["date"], inputs[i]["bike"])
    train = sorted((i for i, x in inputs.items() if TRAIN[0] <= x["date"] <= TRAIN[1] and i not in seeds), key=key)
    val = sorted((i for i, x in inputs.items() if VAL[0] <= x["date"] <= VAL[1] and i not in seeds), key=key)
    p = {"train": train, "val": val, "seeds": sorted(seeds)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan.json").write_text(json.dumps(p, indent=0), encoding="utf-8")
    return p


def load_plan() -> dict:
    f = OUT / "plan.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else plan()


def line(pid: str, i: dict) -> str:
    """One bike-day on one line: everything a drafter needs, nothing else."""
    raising = [c for c in i["reasons"] if REASONS[c] != "info"]
    info = [c for c in i["reasons"] if REASONS[c] == "info"]
    p = [f"{pid} {i['status'].upper()} [{', '.join(raising) or '-'}{' | info: ' + ', '.join(info) if info else ''}]"]
    if i["km"] is not None:
        s = f"km {i['km']} (yd {i['km_yesterday']}, avg7 {i['km_avg_7d']})"
        if i["km_over_allowance"]:
            s += (f" OVER {i['km_over_allowance']}" if i["km_over_allowance"] >= OVERAGE_MENTION_KM
                  else f" over {i['km_over_allowance']} (leave out)")
        p.append(s)
    else:
        p.append("km none")
    if i["low_km_days"]:
        p.append(f"<100 for {i['low_km_days']}d")
    if i["whpkm"] is not None:
        s = f"Wh/km {i['whpkm']}"
        if i["whpkm_baseline"] is not None:
            s += f" vs {i['whpkm_baseline']} ({i['whpkm_change_pct']:+}%)"
        if i["avg_current_a"] is not None:
            s += f" {i['avg_current_a']}A"
        p.append(s)
    if i["over55_pct"]:
        p.append(f">55 {i['over55_pct']}%" + (f" run>60 {i['longest_over60_s']}s" if i["longest_over60_s"] else ""))
    if i["tyre_ratio_drop_pct"] is not None:
        d = i["tyre_ratio_drop_pct"]
        p.append(f"tyre ratio {'DOWN' if d > 0 else 'up'} {abs(d)}%")
    if i["max_motor_temp_c"] is not None:
        p.append(f"motor {i['max_motor_temp_c']}C ctrl {i['max_controller_temp_c']}C")
    p.append("faults no-CAN" if i["fault_events"] is None else f"faults {i['fault_events']} ({i['fault_days_7d']}/7d)")
    if i["rider_tenure_days"] is not None:
        p.append(f"rider {i['rider_tenure_days']}d" + (" CHANGED" if i["rider_changed"] else "")
                 + (f" {i['riders_30d']}r/30d" if i["riders_30d"] else ""))
    if i["days_since_service"] is not None:
        p.append(f"svc {i['days_since_service']}d" + (f" ({i['service_overdue_days']}d overdue)" if i["service_overdue_days"] else ""))
    if i.get("rent_overdue_days") is not None:
        p.append("rent ok" if not i["rent_overdue_days"] else f"RENT {i['rent_overdue_days']}d OVERDUE")
    if i["open_tickets"]:
        p.append(f"tickets {i['open_tickets']} {'/'.join(i['open_ticket_types'])}")
    if i["data"] != "ok":
        p.append(f"DATA {i['data'].upper()}")
    if i["status_yesterday"]:
        new = [c for c in (i["new_reasons"] or []) if REASONS[c] != "info"]
        p.append(f"yday {i['status_yesterday']}" + (f" new: {', '.join(new)}" if new else ""))
    return " | ".join(p)


def compose(inp: dict, why: str, action: str) -> str:
    """STATUS always comes from the input as it is NOW, so a rule change cannot leave a stale note."""
    return f"STATUS: {inp['status']}\nWHY: {why.strip()}\nACTION: {action.strip()}"


def seed_parts(s: dict) -> tuple[str, str]:
    lines = {ln.split(":", 1)[0]: ln.split(":", 1)[1].strip() for ln in s["note"].splitlines() if ":" in ln}
    return lines["WHY"], lines["ACTION"]


def recheck() -> list[str]:
    """Re-check every stored draft against the current inputs; return the ids that now fail."""
    inputs = {e["id"]: e["input"] for e in read_jsonl(DATA / "inputs.jsonl")}
    drafts = read_jsonl(OUT / "drafts.jsonl")
    bad = []
    for d in drafts:
        inp = inputs[d["id"]]
        rep = check_pair(compose(inp, d["why"], d["action"]), inp)
        d["ok"] = rep.ok
        if not rep.ok:
            bad.append(d["id"])
            print(f"FAIL {d['id']} [{inp['status']}: {', '.join(inp['reasons'])}]: " + "; ".join(
                [f'"{m.text}" {m.status}' for m in rep.ungrounded] + rep.format_problems))
    write_jsonl(OUT / "drafts.jsonl", drafts)
    return bad


def all_ids(p: dict) -> list[str]:
    return p["train"] + p["val"]


def cmd_batch(n: int, size: int) -> None:
    p = load_plan()
    inputs = {e["id"]: e["input"] for e in read_jsonl(DATA / "inputs.jsonl")}
    ids = all_ids(p)[(n - 1) * size: n * size]
    done = {d["id"] for d in read_jsonl(OUT / "drafts.jsonl") if d["ok"]}
    print(f"batch {n}: {len(ids)} bike-days ({sum(i in done for i in ids)} already drafted)")
    for pid in ids:
        if pid not in done:
            print(line(pid, inputs[pid]))


def cmd_add(path: str) -> int:
    inputs = {e["id"]: e["input"] for e in read_jsonl(DATA / "inputs.jsonl")}
    drafts = {d["id"]: d for d in read_jsonl(OUT / "drafts.jsonl")}
    new = json.loads(Path(path).read_text(encoding="utf-8"))
    bad = 0
    for pid, (why, action) in new.items():
        inp = inputs[pid]
        rep = check_pair(compose(inp, why, action), inp)
        drafts[pid] = {"id": pid, "why": why.strip(), "action": action.strip(), "ok": rep.ok}
        if not rep.ok:
            bad += 1
            print(f"FAIL {pid}: " + "; ".join([f'"{m.text}" {m.status}' for m in rep.ungrounded] + rep.format_problems))
    write_jsonl(OUT / "drafts.jsonl", list(drafts.values()))
    print(f"added {len(new)}, {len(new) - bad} pass, {bad} fail")
    return 1 if bad else 0


def cmd_status() -> None:
    p = load_plan()
    ok = {d["id"] for d in read_jsonl(OUT / "drafts.jsonl") if d["ok"]}
    ids = all_ids(p)
    nxt = next((k // BATCH + 1 for k, i in enumerate(ids) if i not in ok), None)
    print(f"train {sum(i in ok for i in p['train'])}/{len(p['train'])} + {len(p['seeds'])} seeds | "
          f"val {sum(i in ok for i in p['val'])}/{len(p['val'])} | batches of {BATCH}: "
          f"{-(-len(ids) // BATCH)} | next batch: {nxt}")


def cmd_build() -> None:
    p = load_plan()
    inputs = {e["id"]: e["input"] for e in read_jsonl(DATA / "inputs.jsonl")}
    recheck()
    drafts = {d["id"]: d for d in read_jsonl(OUT / "drafts.jsonl") if d["ok"]}
    seeds = read_jsonl(DATA / "seed_pairs.jsonl")
    note = lambda i: compose(inputs[i], drafts[i]["why"], drafts[i]["action"])
    # Seeds are re-read against today's input and rules; one the rules broke is redrafted
    # like any other note (its id then sits in drafts and the seed copy is skipped).
    train = [{"id": s["id"], "input": inputs[s["id"]], "note": compose(inputs[s["id"]], *seed_parts(s)),
              "source": "seed"} for s in seeds if s["id"] not in drafts
             and check_pair(compose(inputs[s["id"]], *seed_parts(s)), inputs[s["id"]]).ok]
    train += [{"id": s["id"], "input": inputs[s["id"]], "note": note(s["id"]), "source": "seed, redrafted"}
              for s in seeds if s["id"] in drafts]
    train += [{"id": i, "input": inputs[i], "note": note(i), "source": "draft"} for i in p["train"] if i in drafts]
    val = [{"id": i, "input": inputs[i], "note": note(i), "source": "draft"} for i in p["val"] if i in drafts]
    for rows in (train, val):   # stale drafts (input rebuilt since) must not slip through
        for r in rows:
            assert check_pair(r["note"], r["input"]).ok, r["id"]
    write_jsonl(OUT / "train.jsonl", train)
    write_jsonl(OUT / "val.jsonl", val)
    mix = lambda rows: dict(Counter(r["input"]["status"] for r in rows))
    acts = Counter(r["note"].splitlines()[-1].split(":", 1)[1].strip() for r in train)
    print(f"train {len(train)} {mix(train)} | val {len(val)} {mix(val)}")
    print("train actions:", dict(acts.most_common()))
    missing = [a for a in ACTIONS if a not in acts]
    if missing:
        print("actions never used in train:", missing)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    b = sub.add_parser("batch")
    b.add_argument("n", type=int)
    b.add_argument("--size", type=int, default=BATCH)
    a = sub.add_parser("add")
    a.add_argument("path")
    sub.add_parser("status")
    sub.add_parser("recheck")
    sub.add_parser("build")
    x = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if x.cmd == "plan":
        p = plan()
        print(f"train {len(p['train'])} + {len(p['seeds'])} seeds | val {len(p['val'])}")
    elif x.cmd == "batch":
        cmd_batch(x.n, x.size)
    elif x.cmd == "add":
        return cmd_add(x.path)
    elif x.cmd == "status":
        cmd_status()
    elif x.cmd == "recheck":
        bad = recheck()
        print(f"{len(bad)} drafts fail against the current inputs")
        return 1 if bad else 0
    else:
        cmd_build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
