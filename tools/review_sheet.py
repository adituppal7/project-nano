"""Ops review workbook for seed pairs: build it, then collect the corrections.

    tools/.venv/Scripts/python.exe tools/review_sheet.py build   data/seed_pairs_draft.jsonl data/review/seed_review.xlsx
    tools/.venv/Scripts/python.exe tools/review_sheet.py collect data/review/seed_review.xlsx data/seed_pairs_draft.jsonl data/seed_pairs.jsonl

`build` lays each draft beside the facts the model will see, with yellow
columns for ops: a verdict, their own WHY/ACTION, a comment. `collect` reads
the returned workbook, assembles the final notes, and runs them through the
same grounding + format check as model output. A number ops writes that is
not in the input is reported: either the input needs that field, or the note
should not claim it.

Needs openpyxl (tools/.venv); the nano package itself stays stdlib-only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nano.features import REASONS  # noqa: E402
from nano.describe import PLAIN, facts_text, reasons_text, split_note as _split  # noqa: E402
from nano.grounding import ACTIONS, WHY_MAX_WORDS, WHY_MIN_WORDS, check_pair  # noqa: E402

VERDICTS = ("OK", "Edit", "Wrong status")
ACTION_HELP = {
    "none": "Nothing to do today",
    "tyre check": "Check tyre pressure / condition at the next swap or visit",
    "brake check": "Check for brake drag",
    "battery check": "Battery or charging problem",
    "electrical check": "Motor, controller or wiring faults",
    "call rider": "Talk to the rider: usage, riding style, where the bike is",
    "check tracker": "Data feed problem: tracker or CAN wiring",
    "book service": "Schedule the periodic service",
}
FIRES_WHEN = {
    "missing_data": "On rent, and no distance, GPS or CAN at all",
    "overspeed": "Over 5% of moving time above 55 km/h, or one run of 90 s+ above 60",
    "tyre_pressure": "GPS-speed / motor-RPM ratio dropped well below its 30-day median",
    "rolling_load": "Energy residual CUSUM alarm: sustained, not one day",
    "habitual_overload": "Energy above 2 sigma on 3 of the last 5 days",
    "low_km_streak": "Under 100 km 3+ days running, and a drop from the rider's normal or a bike problem",
    "new_faults": "Fault events today and none on the previous 7 days",
    "fault_spike": "20 or more fault events today",
    "urgent_ticket": "An open ticket at high or critical priority",
    "tyre_pressure_watch": "The GPS/RPM ratio has drifted down, not yet to the flag level",
    "rolling_load_watch": "Energy use has drifted up against the bike's normal, not yet to the flag level",
    "overload_watch": "The overload detector says watch",
    "distance_drop": "Today under half the 7-day average (average at least 60 km)",
    "low_km_day": "Under 70 km today (not the handover day); a rider not riding cannot pay rent",
    "low_km_streak_usual": "Under 100 km 3+ days running, 7-day average also under 100, nothing on the bike",
    "open_ticket": "Any other open ticket",
    "service_overdue": "More than 14 days past the service due date",
    "partial_data": "Distance or CAN missing for the day",
    "new_rider": "Rider took the bike today or yesterday",
    "overspeed_watch": "Some time above 55, under the flag level (59% of days)",
    "over_allowance": "Today above 140 km (48% of days)",
    "faults": "Under 20 fault events, and faults on earlier days too (23 of 27 bikes)",
}

ARIAL = "Arial"
YELLOW = PatternFill("solid", fgColor="FFF4B3")
HEAD = PatternFill("solid", fgColor="2C2C2A")
GREY = PatternFill("solid", fgColor="F1EFE8")
STATUS_FILL = {"attention": PatternFill("solid", fgColor="F7C1C1"),
               "watch": PatternFill("solid", fgColor="FAC775"),
               "ok": PatternFill("solid", fgColor="C0DD97"),
               "no_data": PatternFill("solid", fgColor="D3D1C7")}
THIN = Side(style="thin", color="D3D1C7")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")

COLUMNS = [  # header, width, key
    ("#", 5, "n"), ("Bike", 15, "bike"), ("Date", 11, "date"), ("Status", 11, "status"),
    ("Flagged because", 30, "reasons"), ("Facts the model sees", 50, "facts"),
    ("Draft WHY", 50, "why"), ("Draft ACTION", 14, "action"),
    ("Verdict", 13, "verdict"), ("Your WHY (if Edit)", 50, "ops_why"),
    ("Your ACTION (if Edit)", 16, "ops_action"), ("Comment", 32, "ops_comment"), ("id", 4, "id"),
]
HEADER_ROW, EXAMPLE_ROW, FIRST_ROW = 9, 10, 11


def _write_row(ws, r: int, values: dict, example: bool = False):
    for c, (_, _, key) in enumerate(COLUMNS, 1):
        cell = ws.cell(row=r, column=c, value=values.get(key))
        cell.font = Font(name=ARIAL, size=10, italic=example, color="5F5E5A" if example else "000000")
        cell.alignment = WRAP
        cell.border = BOX
        if key in ("verdict", "ops_why", "ops_action", "ops_comment"):
            cell.fill = GREY if example else YELLOW
        elif example:
            cell.fill = GREY
    if not example:
        ws.cell(row=r, column=4).fill = STATUS_FILL[values["status"]]
    lines = max(values.get("facts", "").count("\n") + 1,
                len(values.get("why", "")) // 55 + 1,
                len(values.get("reasons", "")) // 32 + 1)
    ws.row_dimensions[r].height = max(45, 13.5 * lines)


def build(pairs_path: str, out_path: str, verdicts_path: str | None = None) -> None:
    pairs = [json.loads(ln) for ln in Path(pairs_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    wb = Workbook()
    ws = wb.active
    ws.title = "Review"
    dates = sorted(p["input"]["date"] for p in pairs)

    ws["A1"] = f"Project Nano: draft bike notes for ops review ({len(pairs)} bike-days, {dates[0]} to {dates[-1]})"
    ws["A1"].font = Font(name=ARIAL, size=14, bold=True)
    legend = [
        "Fill in only the yellow columns (I to L). Everything else is data or a draft.",
        "Verdict: OK = use the draft as written.  Edit = write your version in J and K.  "
        "Wrong status = the flags themselves look wrong for this bike; explain in L.",
        f"Your WHY: {WHY_MIN_WORDS} to {WHY_MAX_WORDS} words. Use only the numbers in column F: the model "
        "will only ever see those, so any other figure would be one it invents.",
        "Your ACTION: pick from the dropdown (meanings on the Actions tab). ok means none; "
        "attention is never none.",
        "Row 10 (grey) is a worked example, not one of the notes to review.",
        "What matters most: would this note make you do the right thing today? "
        "Say what you would want to read at 20:00.",
    ]
    for k, text in enumerate(legend, 3):
        ws.cell(row=k, column=1, value=text).font = Font(name=ARIAL, size=10)
    for c, (head, width, _) in enumerate(COLUMNS, 1):
        cell = ws.cell(row=HEADER_ROW, column=c, value=head)
        cell.font = Font(name=ARIAL, size=10, bold=True, color="FFFFFF")
        cell.fill = HEAD
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = BOX
        ws.column_dimensions[cell.column_letter].width = width
    ws.row_dimensions[HEADER_ROW].height = 30
    ws.column_dimensions["M"].hidden = True

    _write_row(ws, EXAMPLE_ROW, {
        "n": "e.g.", "bike": "(example)", "date": "", "status": "attention",
        "reasons": "Under 100 km for 3+ days running\nTyre ratio drifting (not yet flagged)",
        "facts": "Distance: 75 km (yesterday 58, 7-day avg 91)\nUnder 100 km: 3 day(s) running\n"
                 "Tyre (GPS/RPM) ratio: down 4.0% vs 30-day median",
        "why": "Under 100 km for 3 days running, 75 km today, and the GPS/RPM ratio is down 4.0%.",
        "action": "tyre check", "verdict": "Edit",
        "ops_why": "3 days under 100 km and the tyre ratio is down 4.0%: check the tyre at the "
                   "hub first, then ask the rider why distance is down.",
        "ops_action": "tyre check",
        "ops_comment": "Riders often cut trips short on a soft tyre without reporting it.",
    }, example=True)

    for n, p in enumerate(pairs, 1):
        inp = p["input"]
        why, action = _split(p["note"])
        _write_row(ws, FIRST_ROW + n - 1, {
            "n": n, "bike": inp["bike"], "date": inp["date"], "status": inp["status"],
            "reasons": reasons_text(inp), "facts": facts_text(inp), "why": why, "action": action,
            "id": p["id"]})
    last = FIRST_ROW + len(pairs) - 1

    # Answers already given (e.g. in chat) survive a rebuild: {id: {verdict, why, action, comment}}
    if verdicts_path and Path(verdicts_path).exists():
        given = json.loads(Path(verdicts_path).read_text(encoding="utf-8"))
        cols = {"verdict": 9, "why": 10, "action": 11, "comment": 12}
        for n, p in enumerate(pairs):
            for k, c in cols.items():
                if given.get(p["id"], {}).get(k):
                    ws.cell(row=FIRST_ROW + n, column=c, value=given[p["id"]][k])

    dv_v = DataValidation(type="list", formula1='"' + ",".join(VERDICTS) + '"', allow_blank=True)
    dv_a = DataValidation(type="list", formula1='"' + ",".join(ACTIONS) + '"', allow_blank=True)
    for dv in (dv_v, dv_a):
        dv.error, dv.errorTitle, dv.showErrorMessage = "Pick a value from the list.", "Not on the list", True
        ws.add_data_validation(dv)
    dv_v.add(f"I{EXAMPLE_ROW}:I{last}")
    dv_a.add(f"K{EXAMPLE_ROW}:K{last}")
    ws["F9"].comment = Comment("Built by nano/features.py from the export. The note may quote any "
                               "number shown here and nothing else.", "Project Nano")
    ws.freeze_panes = ws.cell(row=FIRST_ROW - 1, column=5)

    ref = wb.create_sheet("Flags explained")
    ref.append(["Flag", "In plain words", "Raises status to", "Fires when"])
    for code, sev in REASONS.items():
        ref.append([code, PLAIN[code], "does not (listed only)" if sev == "info" else sev, FIRES_WHEN[code]])
    acts = wb.create_sheet("Actions")
    acts.append(["Action", "Use it when"])
    for a in ACTIONS:
        acts.append([a, ACTION_HELP[a]])
    for sheet, widths in ((ref, (22, 44, 22, 70)), (acts, (18, 60))):
        for c, w in enumerate(widths, 1):
            sheet.column_dimensions[sheet.cell(row=1, column=c).column_letter].width = w
        for row in sheet.iter_rows():
            for cell in row:
                cell.font = Font(name=ARIAL, size=10, bold=cell.row == 1,
                                 color="FFFFFF" if cell.row == 1 else "000000")
                cell.alignment = WRAP
                cell.border = BOX
                if cell.row == 1:
                    cell.fill = HEAD
        sheet.freeze_panes = "A2"

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    print(f"wrote {out_path}: {len(pairs)} notes, rows {FIRST_ROW}-{last}")


def collect(xlsx_path: str, pairs_path: str, out_path: str) -> int:
    drafts = {json.loads(ln)["id"]: json.loads(ln)
              for ln in Path(pairs_path).read_text(encoding="utf-8").splitlines() if ln.strip()}
    ws = load_workbook(xlsx_path)["Review"]
    col = {key: c for c, (_, _, key) in enumerate(COLUMNS, 1)}
    out, pending, disputed, problems = [], [], [], 0
    for r in range(FIRST_ROW, ws.max_row + 1):
        pid = ws.cell(row=r, column=col["id"]).value
        if not pid:
            continue
        get = lambda k: (ws.cell(row=r, column=col[k]).value or "").strip()
        verdict, p = get("verdict"), drafts[pid]
        if not verdict:
            pending.append(pid)
            continue
        if verdict == "Wrong status":
            disputed.append((pid, get("ops_comment")))
            continue
        why, action = _split(p["note"])
        if verdict == "Edit":
            why, action = get("ops_why") or why, get("ops_action") or action
        note = f"STATUS: {p['input']['status']}\nWHY: {why}\nACTION: {action}"
        rep = check_pair(note, p["input"])
        if not rep.ok:
            problems += 1
            print(f"CHECK {pid} ({verdict})")
            for m in rep.ungrounded:
                print(f'  {m.status}: "{m.text}"' + (f" (nearest {m.nearest})" if m.nearest else ""))
            for f in rep.format_problems:
                print(f"  format: {f}")
        out.append({"id": pid, "input": p["input"], "note": note, "draft_note": p["note"],
                    "ops_verdict": verdict, "ops_comment": get("ops_comment") or None,
                    "grounded": rep.ok})
    Path(out_path).write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    print(f"{len(out)} pairs -> {out_path} | {sum(o['ops_verdict'] == 'OK' for o in out)} OK, "
          f"{sum(o['ops_verdict'] == 'Edit' for o in out)} edited, {problems} failing the check | "
          f"{len(disputed)} status disputed | {len(pending)} not reviewed")
    for pid, why in disputed:
        print(f"  disputed {pid}: {why}")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("pairs")
    b.add_argument("xlsx")
    b.add_argument("--verdicts", help="JSON of answers already given, re-applied after the rebuild")
    c = sub.add_parser("collect")
    c.add_argument("xlsx")
    c.add_argument("pairs")
    c.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.pairs, a.xlsx, a.verdicts)
        return 0
    return collect(a.xlsx, a.pairs, a.out)


if __name__ == "__main__":
    raise SystemExit(main())
