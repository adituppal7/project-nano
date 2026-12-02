"""Score a set of generated notes: the numbers management and ops will see.

Input: rows of {"id", "input", "note", "raw", "seconds", "completion_tokens"}.

1. Grounding (the brief's first measure): notes with zero ungrounded figures,
   and ungrounded figures per hundred.
2. Format and rules: the three-line shape, STATUS copied, ACTION on the list
   and consistent with STATUS, overage and low km stated.
3. Coverage (a heuristic, not a judgement): does WHY touch every reason that
   raised the status? Keyword based, so it can only catch a note that ignores
   the point, never prove a note is good. The blind ops test does that.
4. Speed: seconds per note and tokens per second.

Raw output is scored as written. "cleaned" also reports what a trivial
post-process (drop text before STATUS: and after the ACTION line) would rescue.
"""
from __future__ import annotations

import statistics
from collections import Counter

from nano.features import REASONS
from nano.grounding import check_pair
from nano.prompt import clean

# reason -> words of which WHY must contain at least one (lowercase)
COVER = {
    "missing_data": ("no data", "no distance", "tracker", "silent", "nothing"),
    "partial_data": ("can", "data", "tracker", "feed", "missing"),
    "overspeed": ("55", "60", "speed"),
    "tyre_pressure": ("tyre", "tire", "ratio", "pressure"),
    "tyre_pressure_watch": ("tyre", "tire", "ratio", "pressure"),
    "rolling_load_watch": ("energy", "load", "wh/km", "brake", "drag"),
    "rolling_load": ("energy", "load", "wh/km", "brake", "drag"),
    "habitual_overload": ("energy", "load", "wh/km", "overload"),
    "overload_watch": ("energy", "load", "wh/km"),
    "low_km_streak": ("km",),
    "low_km_streak_usual": ("km",),
    "low_km_streak_paid": ("km",),
    "low_km_day": ("km",),
    "distance_drop": ("km", "average", "distance"),
    "new_faults": ("fault",),
    "fault_spike": ("fault",),
    "urgent_ticket": ("ticket",),
    "open_ticket": ("ticket",),
    "service_overdue": ("service",),
    "service_late": ("service",),
    "new_rider": ("rider", "new"),
    "overuse": ("overus", "over the allowance", "average", "usage"),
}


def _why(note: str) -> str:
    for ln in note.splitlines():
        if ln.strip().startswith("WHY:"):
            return ln.split(":", 1)[1].strip().lower()
    return ""


def uncovered(note: str, inp: dict) -> list[str]:
    """Status-raising reasons the WHY line never touches."""
    why = _why(note)
    return [c for c in inp["reasons"]
            if REASONS[c] != "info" and c in COVER and not any(w in why for w in COVER[c])]


def _problem_kind(p: str) -> str:
    if p.startswith('"') or p.startswith("says over"):
        return "wrong claim (real number, wrong field or direction)"
    for key, kind in (("expected exactly", "shape (not 3 lines)"), ("STATUS is", "status not copied"),
                      ("WHY is", "WHY length"), ("not one of", "action not on list"),
                      ("but ACTION", "action vs status"), ("over the allowance", "overage not stated"),
                      ("low km day", "low km not stated")):
        if key in p:
            return kind
    return "other"


def score(rows: list[dict]) -> dict:
    n = len(rows)
    raw = [check_pair(r["note"], r["input"]) for r in rows]
    cleaned = [check_pair(clean(r["note"]), r["input"]) for r in rows]
    figures = sum(len(rep.mentions) for rep in raw)
    bad_figs = sum(len(rep.ungrounded) for rep in raw)
    problems = Counter(_problem_kind(p) for rep in raw for p in rep.format_problems)
    unc = [uncovered(r["note"], r["input"]) for r in rows]
    by_status = Counter(r["input"]["status"] for r in rows)
    actions = Counter((r["input"]["status"], (r["note"].splitlines() or [""])[-1].replace("ACTION:", "").strip())
                      for r in rows)
    passed_by_status = Counter(r["input"]["status"] for r, rep in zip(rows, raw) if rep.ok)
    kinds = [{_problem_kind(p) for p in rep.format_problems} for rep in raw]
    false_claims = sum(any(k.startswith("wrong claim") for k in ks) for ks in kinds)
    over_days = [i for i, r in enumerate(rows) if "over_allowance" in r["input"]["reasons"]]
    over_missed = sum("overage not stated" in kinds[i] for i in over_days)

    def mentioned(code: str) -> str:
        days = [i for i, r in enumerate(rows) if code in r["input"]["reasons"]]
        return f"{sum(code not in unc[i] for i in days)}/{len(days)}"

    secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
    toks = sum(r.get("completion_tokens") or 0 for r in rows)
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    return {
        "notes": n,
        "status_mix": dict(by_status),
        "pass_all_checks_pct": pct(sum(rep.ok for rep in raw), n),
        "pass_all_checks_after_cleanup_pct": pct(sum(rep.ok for rep in cleaned), n),
        "gate_fallbacks": n - sum(rep.ok for rep in cleaned),   # nano.guard.gate cleans, then ships or falls back
        "pass_by_status": {s: f"{passed_by_status[s]}/{k}" for s, k in sorted(by_status.items())},
        "false_claim_notes": false_claims,
        "overspeed_mentioned": mentioned("overspeed"),
        "overage_stated": f"{len(over_days) - over_missed}/{len(over_days)}",
        "grounded_notes_pct": pct(sum(rep.grounded for rep in raw), n),
        "figures": figures,
        "ungrounded_figures": bad_figs,
        "ungrounded_per_100_figures": pct(bad_figs, figures),
        "format_ok_pct": pct(sum(not rep.format_problems for rep in raw), n),
        "format_problems": dict(problems.most_common()),
        "covers_every_raising_reason_pct": pct(sum(not u for u in unc), n),
        "most_missed_reasons": dict(Counter(c for u in unc for c in u).most_common(6)),
        "actions_by_status": {f"{s} -> {a}": k for (s, a), k in sorted(actions.items())},
        "seconds_per_note_median": round(statistics.median(secs), 2) if secs else None,
        "seconds_per_note_max": round(max(secs), 2) if secs else None,
        "tokens_per_second": round(toks / sum(secs), 1) if secs and sum(secs) else None,
    }
