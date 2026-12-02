"""Raw bike-day rows -> model input JSON, point-in-time.

Every figure a note may cite is computed here, from rows dated on or before
the day being described. Nothing looks ahead, so one function builds training
inputs from history and tonight's live input, and the grounding check can
treat the input as the complete list of numbers the note is allowed to use.

    python -m nano.features data/raw/bike_days.json -o data/inputs.jsonl --summary

Two layers:

1. `energy_status()` is a line-for-line port of `energy_fleet_status()`
   (supabase patch_121), evaluated as of any past day instead of only today.
   It decides the D1 overspeed / D2 tyre / D3 overload flags exactly as the ops
   report does, so the model is trained on the same judgement ops already sees.
   `tests/test_parity.py` runs the real SQL function beside it.

2. `build_inputs()` adds usage, faults, servicing, tickets and data-quality
   facts, turns everything into reason codes, and picks one status per
   bike-day. The model never decides status; it explains it.

Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from nano.grounding import OVERAGE_MENTION_KM, SERVICE_CALL_DAYS   # thresholds the checks share

# --------------------------------------------------------------------------
# Policy. DRAFT until ops signs off in week 1. The first six mirror the live
# daily report so the notes and the report never disagree about a threshold.
# --------------------------------------------------------------------------
KM_ALLOWANCE = 140            # report_daily_data v_km_allotted
LOW_KM = 100                  # report_daily_data v_low_km
LOW_KM_DAYS = 3               # report_daily_data v_low_km_days
VERY_LOW_KM = 70              # ops, 2026-10-09: a single day is flagged only under 70 km
OVERSPEED_KMPH = 55           # overspeed_rollup_daily: sustained > 55
OVERSPEED_LONG_KMPH = 60      # overspeed_rollup_daily: excursion > 60
SERVICE_INTERVAL_DAYS = 14    # service_autobump.sql: next_service_due = serviced_at + 14
SERVICE_OVERDUE_FLAG = 14     # report: service_overdue_2w (due date more than 14 days past)
AVG_WINDOW_DAYS = 7           # km average window
AVG_MIN_DAYS = 3              # need this many days in the window to quote an average
DISTANCE_DROP_FRAC = 0.5      # today under half the 7-day average ...
DISTANCE_DROP_MIN_AVG = 60    # ... and the average is a working bike's average
NEW_FAULT_LOOKBACK = 7        # "new" = none on any of the previous 7 days ...
NEW_FAULT_MIN_HISTORY = 3     # ... of which at least 3 had CAN data
FAULT_SPIKE = 20              # fault events in a day: ~top 5% of fault days (measured 2026-09-29)
# Ops decisions from the blind rating, 2026-10-22 (FORMAT.md, "Ops decisions"):
OVERUSE_KM = 80               # this far over today ...
OVERUSE_AVG_KM = 200          # ... or a 7-day average this high: call the rider (status watch)
OPS_OVERSPEED_PCT = 10        # D1 still flags at 5% / 90 s (prod parity); ops acts only at
OPS_OVERSPEED_S = 180         # 10% of moving time over 55, or one run over 60 of 3 minutes
NEW_RIDER_GRACE_DAYS = 3      # "riders get used to it first": no low-km flags in their first 3 days

# energy_fleet_status() constants, verbatim
BASELINE_WINDOW_DAYS = 30     # day > current_date - 30
SIGMA_FLOOR_MIN = Decimal("2.5")
RATIO_SIGMA_FLOOR = Decimal("0.3")
CUSUM_K = Decimal("0.5")
CUSUM_H = Decimal("5.0")
MIN_DAYS = 6
MIN_TRIPS = 20
OVER_FRAC = Decimal("0.05")
EXC_S = 90

LIMITS = {
    "km_allowance": KM_ALLOWANCE,
    "low_km": LOW_KM,
    "low_km_days": LOW_KM_DAYS,
    "very_low_km": VERY_LOW_KM,
    "overspeed_kmph": OVERSPEED_KMPH,
    "overspeed_long_kmph": OVERSPEED_LONG_KMPH,
    "service_interval_days": SERVICE_INTERVAL_DAYS,
    "avg_window_days": AVG_WINDOW_DAYS,
    "baseline_window_days": BASELINE_WINDOW_DAYS,
    "fault_spike": FAULT_SPIKE,
    "overspeed_flag_pct": OPS_OVERSPEED_PCT,       # ops acts at this share of moving time over 55
    "overspeed_flag_s": OPS_OVERSPEED_S,           # ... or one run over 60 this long
    "overage_mention_km": OVERAGE_MENTION_KM,
    "overuse_km": OVERUSE_KM,
    "overuse_avg_km": OVERUSE_AVG_KM,
    "new_rider_grace_days": NEW_RIDER_GRACE_DAYS,
    "service_call_days": SERVICE_CALL_DAYS,        # ops, 2026-10-31: this late, raise it with the rider
}

# reason code -> severity. The status is the worst severity present.
# "info" reasons are listed so a note can mention them, but never raise the
# status: on the real fleet they fire on ordinary days (FORMAT.md, "Measured").
REASONS = {
    "missing_data": "attention",      # on rent, no distance and no telemetry at all
    "overspeed": "attention",         # D1 flag at the ops level (OPS_OVERSPEED_PCT / _S)
    "overuse": "watch",               # OVERUSE_KM over today or a 7-day average of OVERUSE_AVG_KM
    "tyre_pressure": "attention",     # D2 flag from the GPS/RPM ratio
    "rolling_load": "attention",      # D2 flag from the energy CUSUM
    "habitual_overload": "attention", # D3 flag
    "low_km_streak": "attention",     # under LOW_KM on each of the last LOW_KM_DAYS days, and
                                      # either a drop from the rider's normal or the bike may be why
    "new_faults": "attention",        # fault events today, none in the previous week
    "fault_spike": "attention",       # FAULT_SPIKE or more fault events today
    "urgent_ticket": "attention",     # open ticket at high or critical priority
    "tyre_pressure_watch": "watch",   # D2 watch from the GPS/RPM ratio (tyre)
    "rolling_load_watch": "watch",    # D2 watch from the energy residual (load, brake drag, tyre)
    "overload_watch": "watch",        # D3 watch
    "distance_drop": "watch",         # today under half the 7-day average
    "low_km_day": "watch",            # under VERY_LOW_KM today. Ops, 2026-10-09: a rider who
                                      # is not riding cannot pay the rent
    "low_km_streak_usual": "watch",   # a streak that is this rider's normal (7-day average under
                                      # LOW_KM) with nothing on the bike to explain it
    "low_km_streak_paid": "watch",    # a streak that is a drop, but rent is up to date and nothing on
                                      # the bike explains it: noted, no call (ops, 2026-10-22)
    "open_ticket": "watch",
    "service_overdue": "watch",       # more than SERVICE_OVERDUE_FLAG days past due
    "service_late": "watch",          # SERVICE_CALL_DAYS+ days past due: raise it with the rider (ops, 2026-10-31)
    "partial_data": "watch",          # one of the feeds is missing
    "new_rider": "watch",             # rider took the bike today or yesterday
    "overspeed_watch": "info",        # D1 watch, or a D1 flag below the ops level
    "over_allowance": "info",         # OVERAGE_MENTION_KM or more over KM_ALLOWANCE today
    "rent_overdue": "info",           # a rent due is unpaid past its date; decides the low-km action
    "faults": "info",                 # recurring low-level fault events: 23 of 27 bikes
}
SEVERITY = {"attention": 2, "watch": 1, "info": 0}
# Reasons that say something about the bike itself: with one of these, a low-km
# streak may be the bike's fault, not the rider's choice.
BIKE_SIGNALS = {"tyre_pressure", "tyre_pressure_watch", "rolling_load", "rolling_load_watch", "habitual_overload",
                "overload_watch", "new_faults", "fault_spike", "open_ticket", "urgent_ticket"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def pg_round(x, n: int = 0) -> Decimal | None:
    """Postgres numeric round(): half away from zero (Python's round() is not)."""
    if x is None:
        return None
    d = x if isinstance(x, Decimal) else Decimal(str(x))
    return d.quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)


def num(x, n: int = 0):
    """Round for the model input: int at 0 decimals, float otherwise, None passes."""
    r = pg_round(x, n)
    if r is None:
        return None
    return int(r) if n == 0 else float(r)


def median(values) -> Decimal:
    """percentile_cont(0.5): interpolated median.

    Postgres computes it in float8 and the plpgsql variable is numeric, so the
    value passes through float8 -> numeric, which keeps 15 significant digits.
    Matching that keeps the port's rounding identical at the .5 boundaries.
    """
    return Decimal(f"{statistics.median(float(v) for v in values):.15g}")


def _dec(x) -> Decimal | None:
    return None if x is None else Decimal(str(x))


def load_raw(path: str | Path) -> list[dict]:
    """Rows as the Management API returns them. Coerces the few types JSON loses."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    for r in rows:
        r["day"] = date.fromisoformat(str(r["day"])[:10])
        t = r.get("open_ticket_types")
        if isinstance(t, str):
            r["open_ticket_types"] = json.loads(t)
        for k, v in list(r.items()):
            if isinstance(v, str) and k not in ("fleet_code", "plate", "rider_key",
                                                "vdd_rider_key", "open_ticket_top_priority"):
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


# --------------------------------------------------------------------------
# 1. energy_fleet_status(), as of `day`
# --------------------------------------------------------------------------
def fleet_sigma_floor(energy_rows: list[dict], day: date) -> Decimal:
    """v_floor: fleet-wide robust sigma of the residual over the window, >= 2.5."""
    lo = day - timedelta(days=BASELINE_WINDOW_DAYS)
    resid = [r["resid_whpkm"] for r in energy_rows
             if lo < r["day"] <= day and r["resid_whpkm"] is not None]
    if not resid:
        return SIGMA_FLOOR_MIN
    m = median(resid)
    mad = median([abs(Decimal(str(v)) - m) for v in resid])
    return max(SIGMA_FLOOR_MIN, pg_round(Decimal("1.4826") * mad, 2))


def _worst(*states: str) -> str:
    if "flag" in states:
        return "flag"
    if "watch" in states:
        return "watch"
    return "ok" if "ok" in states else "warming"


def energy_status(bike_rows: list[dict], day: date, sigma_floor: Decimal) -> dict | None:
    """One bike's entry in energy_fleet_status() as it would have read on `day`.

    `bike_rows` is every export row for the bike, sorted by day. Returns None
    when the bike has no vehicle_energy_daily row in the window (the SQL
    function skips such bikes).
    """
    lo = day - timedelta(days=BASELINE_WINDOW_DAYS)
    hist = [r for r in bike_rows if r["energy_row"] and r["day"] <= day]
    win = [r for r in hist if r["day"] > lo]
    if not win:
        return None

    with_resid = [r for r in win if r["resid_whpkm"] is not None]
    series = [_dec(r["resid_whpkm"]) for r in with_resid]
    n_days = len(series)
    n_trips = sum(int(r["trips"] or 0) for r in with_resid)
    rseries = [_dec(r["speed_rpm_ratio"]) for r in win if r["speed_rpm_ratio"] is not None]

    latest_energy = next((r for r in reversed(hist) if r["whpkm"] is not None), None)
    whpkm = latest_energy["whpkm"] if latest_energy else None
    cur = latest_energy["avg_current_a"] if latest_energy else None

    # D1 overspeed, from the latest energy-table row
    latest = hist[-1]
    over = _dec(latest["over_lim_frac"]) or Decimal(0)
    exc = int(latest["max_excursion_s"] or 0)
    if over > OVER_FRAC or exc >= EXC_S:
        d1 = "flag"
    elif over > 0 or exc > 0:
        d1 = "watch"
    else:
        d1 = "ok"

    # D2r: GPS/RPM ratio drop (tyre pressure). Downward drift only.
    d2r, rdrop, rz, rlast = "warming", None, None, None
    if len(rseries) >= MIN_DAYS:
        rm0 = median(rseries)
        rmad = median([abs(v - rm0) for v in rseries])
        rsig = max(RATIO_SIGMA_FLOOR, pg_round(Decimal("1.4826") * rmad, 3))
        rlast = rseries[-1]
        rz = pg_round((rlast - rm0) / rsig, 2)
        rdrop = pg_round((rm0 - rlast) / rm0 * 100, 1) if rm0 else None
        rs = Decimal(0)
        for v in rseries:
            rs = max(Decimal(0), rs + (rm0 - v) - CUSUM_K * rsig)
        if rs > CUSUM_H * rsig or rz <= -3:
            d2r = "flag"
        elif rs > Decimal("2.5") * rsig or rz <= -2:
            d2r = "watch"
        else:
            d2r = "ok"

    out = {"whpkm": whpkm, "avg_current_a": cur,
           "over_lim_frac": latest["over_lim_frac"], "max_excursion_s": latest["max_excursion_s"],
           "speed_rpm_ratio": float(rlast) if rlast is not None else None,
           "ratio_drop_pct": float(rdrop) if rdrop is not None else None,
           "ratio_z": float(rz) if rz is not None else None,
           "d1_status": d1, "d2r_status": d2r, "latest_energy_day": latest["day"]}

    if n_days == 0:
        status = ("flag" if "flag" in (d1, d2r) else
                  "watch" if "watch" in (d1, d2r) else
                  "ok" if d2r == "ok" else "warming")
        out.update(days=0, trips=0, resid_whpkm=None, robust_z=None, cusum=None,
                   sigma=None, distinct_riders=0, d2e_status="warming",
                   d2_status=d2r, d3_status="warming", status=status)
        return out

    m0 = median(series)
    mad = median([abs(v - m0) for v in series])
    sig = max(sigma_floor, pg_round(Decimal("1.4826") * mad, 2))
    last = series[-1]
    z = pg_round((last - m0) / sig, 2)
    s = Decimal(0)
    for v in series:
        s = max(Decimal(0), s + (v - m0) - CUSUM_K * sig)
    alarm = s > CUSUM_H * sig
    d3_hits = sum(1 for v in series[-5:] if (v - m0) / sig > 2)
    riders = {r["vdd_rider_key"] for r in bike_rows
              if lo < r["day"] <= day and r.get("vdd_rider_key")}

    ready = n_days >= MIN_DAYS and n_trips >= MIN_TRIPS
    if not ready:
        d2e = "warming"
    elif alarm:
        d2e = "flag"
    elif s > Decimal("2.5") * sig or z >= 2:
        d2e = "watch"
    else:
        d2e = "ok"
    d2 = _worst(d2r, d2e)
    d3 = "warming" if not ready else "flag" if d3_hits >= 3 else "watch" if d3_hits >= 2 else "ok"

    if "flag" in (d1, d2, d3):
        status = "flag"
    elif "watch" in (d1, d2, d3):
        status = "watch"
    elif not ready:
        status = "warming"
    else:
        status = "ok"

    out.update(days=n_days, trips=n_trips, resid_whpkm=float(last), robust_z=float(z),
               cusum=float(pg_round(s, 2)), sigma=float(sig), distinct_riders=len(riders),
               d2e_status=d2e, d2_status=d2, d3_status=d3, status=status)
    return out


# --------------------------------------------------------------------------
# 2. the model input
# --------------------------------------------------------------------------
def _low_km_days(by_day: dict, day: date, tenure: int | None) -> int:
    """Consecutive days ending `day`, inside the current rental, under LOW_KM.

    A missing distance counts as 0 km, as in report_daily_data (coalesce ... 0).
    """
    if tenure is None:
        return 0
    start = day - timedelta(days=tenure)
    n, d = 0, day
    while d >= start and n < BASELINE_WINDOW_DAYS:
        r = by_day.get(d)
        if r is None or not r["on_rent"] or (r["km"] or 0) >= LOW_KM:
            break
        n += 1
        d -= timedelta(days=1)
    return n


def _data_state(r: dict) -> str:
    has_km = r["km"] is not None
    has_can = bool(r.get("can_samples"))
    has_gps = bool(r.get("gps_samples"))
    if not has_km and not has_can and not has_gps:
        return "missing"
    if not has_km or not has_can:
        return "partial"
    return "ok"


def build_inputs(rows: list[dict], include_testers: bool = False,
                 only_on_rent: bool = True) -> list[dict]:
    """Every bike-day in `rows` -> {"id", "input"}; filtered to on-rent, non-tester days."""
    by_bike: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_bike[r["fleet_code"]].append(r)
    energy_rows = [r for r in rows if r["energy_row"]]
    floors: dict[date, Decimal] = {}

    out: list[dict] = []
    for bike in sorted(by_bike):
        brs = sorted(by_bike[bike], key=lambda r: r["day"])
        by_day = {r["day"]: r for r in brs}
        prev_input: dict | None = None
        prev_day: date | None = None

        for r in brs:
            day = r["day"]
            if day not in floors:
                floors[day] = fleet_sigma_floor(energy_rows, day)
            en = energy_status(brs, day, floors[day])
            y = by_day.get(day - timedelta(days=1))

            km = num(r["km"])
            km_y = num(y["km"]) if y else None
            window = [by_day.get(day - timedelta(days=i)) for i in range(1, AVG_WINDOW_DAYS + 1)]
            wk = [w["km"] for w in window if w and w["on_rent"] and w["km"] is not None]
            km_avg = num(sum(wk) / len(wk)) if len(wk) >= AVG_MIN_DAYS else None

            base_lo = day - timedelta(days=BASELINE_WINDOW_DAYS)
            prior_wh = [b["whpkm"] for b in brs
                        if base_lo < b["day"] < day and b["whpkm"] is not None]
            wh_base = num(median(prior_wh), 1) if len(prior_wh) >= MIN_DAYS else None
            wh = num(r["whpkm"], 1)
            wh_chg = (num((Decimal(str(wh)) - Decimal(str(wh_base))) / Decimal(str(wh_base)) * 100, 1)
                      if wh is not None and wh_base else None)

            prior_can = [by_day.get(day - timedelta(days=i)) for i in range(1, NEW_FAULT_LOOKBACK + 1)]
            prior_can = [p for p in prior_can if p and p.get("can_samples")]
            fault_days_7d = sum(1 for p in prior_can if (p.get("fault_events") or 0) > 0)
            faults = int(r.get("fault_events") or 0)

            tenure = r["rider_tenure_days"]
            tenure = int(tenure) if tenure is not None else None
            low_days = _low_km_days(by_day, day, tenure)
            dss = r["days_since_service"]
            dss = int(dss) if dss is not None else None
            svc_over = max(0, dss - SERVICE_INTERVAL_DAYS) if dss is not None else None
            data_state = _data_state(r)
            today_energy = en is not None and en["latest_energy_day"] == day

            reasons: list[str] = []
            if r["on_rent"] and data_state == "missing":
                reasons.append("missing_data")
            elif data_state == "partial":
                reasons.append("partial_data")
            if en:
                # D1 describes one day's riding. Only use it when that day is today;
                # the ops report reuses the last row, which would narrate stale speed.
                # Ops, 2026-10-22: 6.2% or a 90 s run "no action needed"; 12.7% or 210 s, act.
                strong = ((r["over_lim_frac"] is not None and r["over_lim_frac"] * 100 >= OPS_OVERSPEED_PCT)
                          or (r["max_excursion_s"] or 0) >= OPS_OVERSPEED_S)
                if today_energy and en["d1_status"] == "flag" and strong:
                    reasons.append("overspeed")
                elif today_energy and en["d1_status"] in ("flag", "watch"):
                    reasons.append("overspeed_watch")
                if en["d2r_status"] == "flag":
                    reasons.append("tyre_pressure")
                if en["d2e_status"] == "flag":
                    reasons.append("rolling_load")
                # Name the half of D2 that is drifting: a "tyre" note on a bike whose
                # GPS/RPM ratio went UP would teach the model a false claim.
                if en["d2r_status"] == "watch" and "tyre_pressure" not in reasons:
                    reasons.append("tyre_pressure_watch")
                if en["d2e_status"] == "watch" and "rolling_load" not in reasons:
                    reasons.append("rolling_load_watch")
                if en["d3_status"] == "flag":
                    reasons.append("habitual_overload")
                elif en["d3_status"] == "watch":
                    reasons.append("overload_watch")
            # Ops, 2026-10-22: no low-km flags in a rider's first NEW_RIDER_GRACE_DAYS days
            # ("riders get used to it first"); the 7-day average then is mostly the last rider's.
            settled = (tenure or 0) >= NEW_RIDER_GRACE_DAYS
            if low_days >= LOW_KM_DAYS and (tenure or 0) >= LOW_KM_DAYS:
                reasons.append("low_km_streak")
            elif settled and km is not None and km_avg and km_avg >= DISTANCE_DROP_MIN_AVG \
                    and km < DISTANCE_DROP_FRAC * km_avg and data_state != "missing":
                reasons.append("distance_drop")
            if (settled and km is not None and km < VERY_LOW_KM
                    and "low_km_streak" not in reasons):
                reasons.append("low_km_day")
            km_over = max(0, km - KM_ALLOWANCE) if km is not None else None
            if km_over is not None and km_over >= OVERAGE_MENTION_KM:
                reasons.append("over_allowance")
            if (km_over or 0) >= OVERUSE_KM or (km_avg or 0) >= OVERUSE_AVG_KM:
                reasons.append("overuse")
            if faults >= FAULT_SPIKE:
                reasons.append("fault_spike")
            elif faults > 0:
                new = fault_days_7d == 0 and len(prior_can) >= NEW_FAULT_MIN_HISTORY
                reasons.append("new_faults" if new else "faults")
            if (r.get("open_tickets") or 0) > 0:
                urgent = r.get("open_ticket_top_priority") in ("high", "critical")
                reasons.append("urgent_ticket" if urgent else "open_ticket")
            if svc_over is not None and svc_over > SERVICE_OVERDUE_FLAG:
                reasons.append("service_overdue")
            elif svc_over is not None and svc_over >= SERVICE_CALL_DAYS:
                reasons.append("service_late")
            if tenure is not None and tenure <= 1:
                reasons.append("new_rider")
            # Ops, 2026-10-09: a low-km streak is a minor flag when it is the rider's
            # usual level and nothing on the bike could be the cause; it needs
            # attention when it is a drop, or when the bike may be why (tyre, faults, ticket).
            # Ops, 2026-10-09 (rule A): "sticking with the average" also means today
            # itself is at least half that average; 13 km against a usual 60 is a drop.
            if ("low_km_streak" in reasons and km_avg is not None and km_avg < LOW_KM
                    and km is not None and km >= DISTANCE_DROP_FRAC * km_avg
                    and not BIKE_SIGNALS & set(reasons)):
                reasons[reasons.index("low_km_streak")] = "low_km_streak_usual"
            # Ops, 2026-10-22: "if rent is up to date ... no need to call rider". With rent
            # paid and nothing on the bike, a low-km streak is noted (watch), not chased;
            # with rent overdue the rider gets a call about it (check_format enforces both).
            rent_overdue = r.get("rent_overdue_days")
            rent_overdue = int(rent_overdue) if rent_overdue is not None else None
            if rent_overdue:
                reasons.append("rent_overdue")
            if rent_overdue == 0 and "low_km_streak" in reasons and not BIKE_SIGNALS & set(reasons):
                reasons[reasons.index("low_km_streak")] = "low_km_streak_paid"

            raising = [c for c in reasons if REASONS[c] != "info"]
            worst = max((SEVERITY[REASONS[c]] for c in raising), default=0)
            status = ("no_data" if raising == ["missing_data"] else
                      "attention" if worst == 2 else "watch" if worst == 1 else "ok")

            rider_changed = (bool(y and y.get("rider_key") and r.get("rider_key")
                                  and y["rider_key"] != r["rider_key"]))
            yesterday = prev_input if prev_day == day - timedelta(days=1) else None

            inp = {
                "bike": bike,
                "date": day.isoformat(),
                "status": status,
                "reasons": reasons,
                "status_yesterday": yesterday["status"] if yesterday else None,
                "new_reasons": ([c for c in reasons if c not in yesterday["reasons"]]
                                if yesterday else None),
                "data": data_state,
                # rider
                "on_rent": bool(r["on_rent"]),
                "rider_tenure_days": tenure,
                "rider_changed": rider_changed,
                "riders_30d": en["distinct_riders"] if en and en["days"] else None,
                # distance
                "km": km,
                "km_yesterday": km_y,
                "km_change": km - km_y if km is not None and km_y is not None else None,
                "km_avg_7d": km_avg,
                "low_km_days": low_days,
                "km_over_allowance": max(0, km - KM_ALLOWANCE) if km is not None else None,
                "active_minutes": r.get("active_minutes"),
                # energy and riding
                "whpkm": wh,
                "whpkm_baseline": wh_base,
                "whpkm_change_pct": wh_chg,
                "avg_current_a": num(r["avg_current_a"], 1),
                "tyre_ratio_drop_pct": (en["ratio_drop_pct"]
                                        if en and r["speed_rpm_ratio"] is not None else None),
                "over55_pct": num(r["over_lim_frac"] * 100, 1) if r["over_lim_frac"] is not None else None,
                "longest_over60_s": r["max_excursion_s"],
                "max_motor_temp_c": num(r["max_motor_temp_c"]),
                "max_controller_temp_c": num(r["max_controller_temp_c"]),
                # faults, servicing, tickets
                "fault_events": faults if r.get("can_samples") else None,
                "fault_days_7d": fault_days_7d,
                "days_since_service": dss,
                "service_overdue_days": svc_over,
                "rent_overdue_days": rent_overdue,
                "open_tickets": int(r.get("open_tickets") or 0),
                "open_ticket_types": list(r.get("open_ticket_types") or []),
                "limits": LIMITS,
            }
            prev_input, prev_day = inp, day

            if only_on_rent and not r["on_rent"]:
                continue
            if not include_testers and r["rider_is_tester"]:
                continue
            out.append({"id": f"{bike}|{day.isoformat()}", "input": inp})
    out.sort(key=lambda e: (e["input"]["date"], e["input"]["bike"]))
    return out


def summarize(entries: list[dict]) -> str:
    days = sorted({e["input"]["date"] for e in entries})
    bikes = {e["input"]["bike"] for e in entries}
    st = Counter(e["input"]["status"] for e in entries)
    rs = Counter(c for e in entries for c in e["input"]["reasons"])
    lines = [f"{len(entries)} bike-days, {len(bikes)} bikes, "
             f"{days[0] if days else '-'} .. {days[-1] if days else '-'} ({len(days)} days)",
             "status:  " + ", ".join(f"{k} {v}" for k, v in st.most_common()),
             "reasons: " + ", ".join(f"{k} {v}" for k, v in rs.most_common())]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("raw", help="JSON rows from sql/export_bike_days.sql")
    ap.add_argument("-o", "--out", help="write JSONL here (default: stdout)")
    ap.add_argument("--from", dest="d_from", help="first day to emit (history before it still counts)")
    ap.add_argument("--to", dest="d_to", help="last day to emit")
    ap.add_argument("--include-testers", action="store_true")
    ap.add_argument("--summary", action="store_true", help="print counts to stderr")
    a = ap.parse_args(argv)

    entries = build_inputs(load_raw(a.raw), include_testers=a.include_testers)
    entries = [e for e in entries
               if (not a.d_from or e["input"]["date"] >= a.d_from)
               and (not a.d_to or e["input"]["date"] <= a.d_to)]
    text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if a.summary:
        print(summarize(entries), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
