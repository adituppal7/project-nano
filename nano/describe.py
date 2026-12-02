"""Plain-English views of a model input: for people (review sheet) and for drafting notes."""
from __future__ import annotations

from nano.features import REASONS

PLAIN = {
    "missing_data": "No data at all today (tracker silent)",
    "overspeed": "Overspeed flag (10%+ of time over 55 km/h, or a 3-minute run over 60)",
    "tyre_pressure": "Tyre pressure flag (GPS/RPM ratio drop)",
    "rolling_load": "Energy use persistently above this bike's normal",
    "habitual_overload": "Habitual overload",
    "low_km_streak": "Under 100 km for 3+ days running",
    "new_faults": "First fault events in a week",
    "fault_spike": "Fault spike (20+ events in a day)",
    "urgent_ticket": "Urgent open ticket",
    "tyre_pressure_watch": "Tyre ratio drifting down (not yet flagged)",
    "rolling_load_watch": "Energy use drifting up (not yet flagged)",
    "overload_watch": "Load trending up (not yet flagged)",
    "distance_drop": "Distance under half the 7-day average",
    "low_km_day": "Under 70 km today",
    "low_km_streak_usual": "Under 100 km for 3+ days, but that is this rider's normal",
    "low_km_streak_paid": "Under 100 km for 3+ days, a drop, but rent is up to date and the bike is fine",
    "rent_overdue": "Rent overdue",
    "open_ticket": "Open ticket",
    "service_overdue": "Service more than 14 days overdue",
    "service_late": "Service 7+ days overdue: raise it with the rider",
    "partial_data": "CAN or distance feed missing",
    "new_rider": "New rider (today or yesterday)",
    "overspeed_watch": "Some time above 55 km/h",
    "over_allowance": "20+ km over the 140 km allowance",
    "overuse": "Heavy overuse: 80+ km over today, or a 7-day average of 200+ km",
    "faults": "Low-level recurring faults",
}


def reasons_text(inp: dict) -> str:
    raising = [PLAIN[c] for c in inp["reasons"] if REASONS[c] != "info"]
    info = [PLAIN[c] for c in inp["reasons"] if REASONS[c] == "info"]
    lines = raising or ["Nothing that raises the status"]
    if info:
        lines.append("Also noted (does not raise status): " + "; ".join(info))
    return "\n".join(lines)


def facts_text(i: dict) -> str:
    L = []
    if i["km"] is not None:
        s = f"Distance: {i['km']} km"
        extra = [f"yesterday {i['km_yesterday']}" if i["km_yesterday"] is not None else None,
                 f"7-day avg {i['km_avg_7d']}" if i["km_avg_7d"] is not None else None]
        extra = [e for e in extra if e]
        if extra:
            s += f" ({', '.join(extra)})"
        if i["km_over_allowance"]:
            s += f"; {i['km_over_allowance']} over allowance"
        L.append(s)
    else:
        L.append("Distance: no data today")
    if i["low_km_days"]:
        L.append(f"Under 100 km: {i['low_km_days']} day(s) running")
    if i["whpkm"] is not None:
        s = f"Energy: {i['whpkm']} Wh/km"
        if i["whpkm_baseline"] is not None:
            s += f" vs baseline {i['whpkm_baseline']} ({i['whpkm_change_pct']:+}%)"
        if i["avg_current_a"] is not None:
            s += f"; avg current {i['avg_current_a']} A"
        L.append(s)
    if i["over55_pct"] is not None:
        s = f"Speed: {i['over55_pct']}% of moving time over 55 km/h"
        if i["longest_over60_s"]:
            s += f"; longest run over 60: {i['longest_over60_s']} s"
        L.append(s)
    if i["tyre_ratio_drop_pct"] is not None:
        d = i["tyre_ratio_drop_pct"]
        L.append(f"Tyre (GPS/RPM) ratio: {'down' if d > 0 else 'up'} {abs(d)}% vs 30-day median")
    if i["max_motor_temp_c"] is not None:
        L.append(f"Peak temps: motor {i['max_motor_temp_c']}°C, controller {i['max_controller_temp_c']}°C")
    if i["fault_events"] is None:
        L.append("Faults: no CAN data today")
    else:
        L.append(f"Faults: {i['fault_events']} events today; faults on {i['fault_days_7d']} of the previous 7 days")
    if i["rider_tenure_days"] is not None:
        s = f"Rider: {i['rider_tenure_days']} days into rental"
        if i["rider_changed"]:
            s += ", changed today"
        if i["riders_30d"]:
            s += f"; {i['riders_30d']} rider(s) in 30 days"
        L.append(s)
    if i["days_since_service"] is not None:
        s = f"Service: {i['days_since_service']} days since last"
        if i["service_overdue_days"]:
            s += f", {i['service_overdue_days']} days overdue"
        L.append(s)
    if i.get("rent_overdue_days") is not None:
        L.append("Rent: " + (f"{i['rent_overdue_days']} day(s) overdue" if i["rent_overdue_days"] else "up to date"))
    if i["open_tickets"]:
        L.append(f"Open tickets: {i['open_tickets']} ({', '.join(i['open_ticket_types'])})")
    L.append("Data: " + {"ok": "complete", "partial": "partial (CAN or distance missing)",
                         "missing": "nothing received today"}[i["data"]])
    if i["status_yesterday"]:
        s = f"Yesterday: {i['status_yesterday']}"
        new = [PLAIN[c] for c in (i["new_reasons"] or []) if REASONS[c] != "info"]
        if new:
            s += "; new today: " + "; ".join(new)
        L.append(s)
    return "\n".join(L)


def split_note(note: str) -> tuple[str, str]:
    lines = {ln.split(":", 1)[0]: ln.split(":", 1)[1].strip() for ln in note.splitlines() if ":" in ln}
    return lines.get("WHY", ""), lines.get("ACTION", "")
