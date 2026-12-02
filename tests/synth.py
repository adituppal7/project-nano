"""A synthetic fleet in the shape of sql/export_bike_days.sql rows.

Eight bikes, each written to trip one detector on its last day, plus a healthy
control. Deterministic (seeded). No real data anywhere in this repo.
"""
from __future__ import annotations

import random
from datetime import date, timedelta

SCENARIOS = {
    "EV-01": "healthy",
    "EV-02": "tyre_leak",        # GPS/RPM ratio falls to -5% over the last 4 days
    "EV-03": "rolling_load",     # energy residual steps up 9 Wh/km for the last 8 days
    "EV-04": "low_km",           # under 100 km on each of the last 3 days
    "EV-05": "tracker_dead",     # on rent, no data at all for the last 2 days
    "EV-06": "new_faults",       # fault events on the last day only
    "EV-07": "new_rider",        # handed to a new rider yesterday
    "EV-08": "overspeed",        # 8% of moving time over 55 on the last day
}


def make_rows(last_day: date, n_days: int = 40, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    first = last_day - timedelta(days=n_days - 1)
    rows = []
    for i, (bike, scenario) in enumerate(SCENARIOS.items()):
        # GPS-speed / motor-RPM x 1000. The ratio's sigma floor in
        # energy_fleet_status is 0.3, about 1% at this scale, which matches the
        # 1.3-4.5% day-to-day CV patch_121 measured on the real fleet.
        base_ratio = 30.0 + i
        for k in range(n_days):
            day = first + timedelta(days=k)
            from_end = (last_day - day).days          # 0 on the last day
            rider = f"r{i}a"
            tenure = k + 5
            if scenario == "new_rider" and from_end <= 1:
                rider, tenure = f"r{i}b", 1 - from_end
            km = round(rng.gauss(118, 8), 1)
            if scenario == "low_km" and from_end <= 2:
                km = round(rng.uniform(40, 90), 1)
            resid = round(rng.gauss(0, 1.5), 2)
            if scenario == "rolling_load" and from_end <= 7:
                resid = round(resid + 9, 2)
            ratio = round(base_ratio * (1 + rng.gauss(0, 0.008)), 3)
            if scenario == "tyre_leak" and from_end <= 3:
                ratio = round(base_ratio * (1 - 0.0125 * (4 - from_end)), 3)
            over = 0.0
            if scenario == "overspeed" and from_end == 0:
                over = 0.08
            faults = 4 if scenario == "new_faults" and from_end == 0 else 0
            dead = scenario == "tracker_dead" and from_end <= 1

            row = {
                "day": day, "fleet_code": bike, "plate": f"TEST{i:02d}",
                "on_rent": True, "rider_key": rider, "rider_is_tester": False,
                "rider_tenure_days": tenure, "vdd_rider_key": None if dead else rider,
                "km": None if dead else km,
                "gps_samples": None if dead else 2000, "can_samples": None if dead else 900,
                "active_minutes": None if dead else 400, "max_speed_kmph": None if dead else 58.0,
                "max_motor_temp_c": None if dead else round(rng.uniform(60, 75), 1),
                "max_controller_temp_c": None if dead else round(rng.uniform(45, 55), 1),
                "fault_events": None if dead else faults,
                "energy_row": not dead,
                "trips": None if dead else 6, "moving_km": None if dead else km,
                "whpkm": None if dead else round(28 + resid + rng.gauss(0, 0.3), 1),
                "resid_whpkm": None if dead else resid,
                "avg_current_a": None if dead else round(rng.gauss(18, 0.5), 1),
                "over_lim_frac": None if dead else over,
                "max_excursion_s": None if dead else 0,
                "speed_rpm_ratio": None if dead else ratio,
                "days_since_service": k % 20, "days_since_repair": None,
                "open_tickets": 0, "open_ticket_types": [], "open_ticket_top_priority": None,
                "tickets_opened_today": 0,
            }
            rows.append(row)
    return rows
