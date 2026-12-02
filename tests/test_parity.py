"""Run the real SQL offline and hold the Python to it.

PGlite (Postgres compiled to WebAssembly) loads a slice of the production
schema, the synthetic fleet, the committed energy_fleet_status() and
sql/export_bike_days.sql. The tests then check that

1. the export returns exactly the facts that were seeded (joins, time zones,
   the rental/tenure logic, tickets open at the end of each day), and
2. nano.features.energy_status(), run on the export's rows, gives the same
   flags and statistics as energy_fleet_status() does in Postgres.

Skipped when Node or PGlite is missing:
    cd tools/pgcheck && npm install
"""
import json
import shutil
import subprocess
import tempfile
import unittest
import uuid
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from nano.features import energy_status, fleet_sigma_floor, load_raw
from tests.synth import make_rows

ROOT = Path(__file__).resolve().parents[1]
PGCHECK = ROOT / "tools" / "pgcheck"
NODE = shutil.which("node") or r"C:\dev\node\node.exe"
HAVE_PGLITE = Path(NODE).exists() and (PGCHECK / "node_modules" / "@electric-sql" / "pglite").exists()

IST = timezone(timedelta(hours=5, minutes=30))


def _id(s: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "project-nano-test/" + s))


def _v(x) -> str:
    if x is None:
        return "null"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, float)):
        return repr(x)
    return "'" + str(x).replace("'", "''") + "'"


def _insert(table: str, cols: list[str], values: list) -> str:
    return f"insert into {table} ({', '.join(cols)}) values ({', '.join(_v(v) for v in values)});"


def seed_sql(rows: list[dict], last: date) -> tuple[str, dict]:
    """Base-table inserts that should export back to `rows`, plus two tickets."""
    out = []
    bikes = sorted({(r["fleet_code"], r["plate"]) for r in rows})
    for code, plate in bikes:
        out.append(_insert("vehicles", ["id", "fleet_code", "plate_number"], [_id(code), code, plate]))
    for rk in sorted({r["rider_key"] for r in rows}):
        out.append(_insert("riders", ["id"], [_id(rk)]))

    spans: dict[tuple, list[date]] = {}
    for r in rows:
        start = r["day"] - timedelta(days=r["rider_tenure_days"])
        span = spans.setdefault((r["fleet_code"], r["rider_key"]), [start, r["day"]])
        span[1] = max(span[1], r["day"])
    for (code, rk), (start, end) in spans.items():
        ended = None if end == last else f"{end} 21:00+05:30"
        out.append(_insert("rentals", ["rider_id", "vehicle_id", "started_at", "ended_at"],
                           [_id(rk), _id(code), f"{start} 10:00+05:30", ended]))

    for r in rows:
        d = r["day"].isoformat()
        if r["km"] is not None:
            out.append(_insert("vehicle_distance_daily", ["vehicle_id", "rider_id", "day", "distance_km"],
                               [_id(r["fleet_code"]), _id(r["rider_key"]), d, r["km"]]))
        if r["can_samples"] is not None:
            out.append(_insert("vehicle_telemetry_daily",
                               ["plate", "day", "gps_samples", "can_samples", "active_minutes",
                                "max_speed_kmph", "max_motor_temp_c", "max_controller_temp_c", "fault_events"],
                               [r["plate"], d, r["gps_samples"], r["can_samples"], r["active_minutes"],
                                r["max_speed_kmph"], r["max_motor_temp_c"], r["max_controller_temp_c"],
                                r["fault_events"]]))
        if r["energy_row"]:
            out.append(_insert("vehicle_energy_daily",
                               ["plate", "day", "trips", "moving_km", "whpkm", "resid_whpkm", "avg_current_a",
                                "over_lim_frac", "max_excursion_s", "speed_rpm_ratio"],
                               [r["plate"], d, r["trips"], r["moving_km"], r["whpkm"], r["resid_whpkm"],
                                r["avg_current_a"], r["over_lim_frac"], r["max_excursion_s"],
                                r["speed_rpm_ratio"]]))
        if r["days_since_service"] == 0:
            out.append(_insert("vehicle_maintenance", ["vehicle_id", "service_type", "serviced_at"],
                               [_id(r["fleet_code"]), "periodic", d]))

    # EV-06: a high-priority battery ticket opened two days ago, still open.
    # EV-01: a rider-linked brake ticket (no vehicle id) opened 10 days ago,
    #        resolved at 10:00 on day -8, so open at the end of days -10 and -9 only.
    rider = {r["fleet_code"]: r["rider_key"] for r in rows if r["day"] == last}
    out.append(_insert("tickets", ["rider_id", "vehicle_id", "category", "priority", "status", "opened_at"],
                       [_id(rider["EV-06"]), _id("EV-06"), "battery", "high", "open",
                        f"{last - timedelta(days=2)} 11:00+05:30"]))
    out.append(_insert("tickets", ["rider_id", "category", "priority", "status", "opened_at", "resolved_at"],
                       [_id(rider["EV-01"]), "brake", "medium", "resolved",
                        f"{last - timedelta(days=10)} 12:00+05:30", f"{last - timedelta(days=8)} 10:00+05:30"]))
    expected_tickets = {
        ("EV-06", last - timedelta(days=k)): (1, ["battery"], "high", 1 if k == 2 else 0) for k in range(3)
    }
    expected_tickets.update({
        ("EV-01", last - timedelta(days=10)): (1, ["brake"], "medium", 1),
        ("EV-01", last - timedelta(days=9)): (1, ["brake"], "medium", 0),
        ("EV-01", last - timedelta(days=8)): (0, [], None, 0),
    })
    # Rent, EV-01's rider: a due on day -6 paid at 11:00 on day -2, and a due on day -3
    # never paid. Overdue at the end of each day = days since the oldest due still open.
    out.append(_insert("payments", ["id", "rider_id", "amount", "completed_at"],
                       [_id("pay-1"), _id(rider["EV-01"]), 2200, f"{last - timedelta(days=2)} 11:00+05:30"]))
    out.append(_insert("payment_schedule", ["rider_id", "due_amount", "due_date", "paid", "paid_payment_id"],
                       [_id(rider["EV-01"]), 2200, (last - timedelta(days=6)).isoformat(), True, _id("pay-1")]))
    out.append(_insert("payment_schedule", ["rider_id", "due_amount", "due_date", "paid"],
                       [_id(rider["EV-01"]), 2200, (last - timedelta(days=3)).isoformat(), False]))
    expected_tickets["rent"] = {last - timedelta(days=k): v
                                for k, v in {7: 0, 6: 0, 5: 1, 3: 3, 2: 1, 0: 3}.items()}
    return "\n".join(out), expected_tickets


@unittest.skipUnless(HAVE_PGLITE, "needs Node and tools/pgcheck/node_modules (npm install)")
class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The export ends yesterday IST, so the synthetic fleet must too.
        cls.last = datetime.now(IST).date() - timedelta(days=1)
        cls.synth = make_rows(cls.last)
        seed, cls.expected_tickets = seed_sql(cls.synth, cls.last)
        with tempfile.TemporaryDirectory() as tmp:
            seed_path = Path(tmp) / "seed.sql"
            seed_path.write_text(seed, encoding="utf-8")
            res = subprocess.run(
                [NODE, "run.mjs", str(PGCHECK / "schema.sql"), str(seed_path),
                 str(ROOT / "sql" / "reference" / "energy_fleet_status_patch121.sql"),
                 str(ROOT / "sql" / "export_bike_days.sql")],
                cwd=PGCHECK, capture_output=True, text=True, encoding="utf-8", timeout=300)
            if res.returncode != 0:
                raise RuntimeError(res.stderr[-3000:])
            out = json.loads(res.stdout)
            rows_path = Path(tmp) / "rows.json"
            rows_path.write_text(json.dumps(out["rows"]), encoding="utf-8")
            cls.exported = load_raw(rows_path)
        cls.sql_status = out["status"]
        cls.today = date.fromisoformat(out["today"])
        cls.by_key = {(r["fleet_code"], r["day"]): r for r in cls.exported}

    def test_export_returns_what_was_seeded(self):
        fields = ["on_rent", "rider_tenure_days", "km", "gps_samples", "can_samples", "fault_events",
                  "energy_row", "trips", "whpkm", "resid_whpkm", "avg_current_a", "over_lim_frac",
                  "max_excursion_s", "speed_rpm_ratio", "max_motor_temp_c", "days_since_service"]
        for s in self.synth:
            e = self.by_key.get((s["fleet_code"], s["day"]))
            self.assertIsNotNone(e, (s["fleet_code"], s["day"]))
            for f in fields:
                self.assertEqual(e[f], s[f], f"{s['fleet_code']} {s['day']} {f}")

    def test_rider_key_is_opaque_and_consistent(self):
        pairs = {(s["rider_key"], self.by_key[(s["fleet_code"], s["day"])]["rider_key"]) for s in self.synth}
        self.assertEqual(len(pairs), len({a for a, _ in pairs}))          # one key per rider
        self.assertTrue(all(len(b) == 10 and a not in b for a, b in pairs))

    def test_on_rent_days_without_data_are_kept(self):
        # rentals start 5 days before the first telemetry day in the synthetic fleet
        extra = [r for r in self.exported if (r["fleet_code"], r["day"]) not in
                 {(s["fleet_code"], s["day"]) for s in self.synth}]
        self.assertTrue(extra)
        for r in extra:
            self.assertTrue(r["on_rent"])
            self.assertIsNone(r["km"])
            self.assertFalse(r["energy_row"])

    def test_rent_overdue_at_end_of_day(self):
        for day, overdue in self.expected_tickets["rent"].items():
            self.assertEqual(self.by_key[("EV-01", day)]["rent_overdue_days"], overdue, day)
        self.assertEqual(self.by_key[("EV-02", self.last)]["rent_overdue_days"], 0)   # no dues at all

    def test_tickets_open_at_end_of_day(self):
        for (bike, day), (n, types, top, opened) in ((k, v) for k, v in self.expected_tickets.items()
                                                     if k != "rent"):
            r = self.by_key[(bike, day)]
            self.assertEqual((r["open_tickets"], r["open_ticket_types"], r["open_ticket_top_priority"],
                              r["tickets_opened_today"]), (n, types, top, opened), f"{bike} {day}")

    def test_energy_status_port_matches_sql(self):
        by_bike = defaultdict(list)
        for r in self.exported:
            by_bike[r["plate"]].append(r)
        energy_rows = [r for r in self.exported if r["energy_row"]]
        floor = fleet_sigma_floor(energy_rows, self.today)
        self.assertEqual(float(floor), float(self.sql_status["sigma_floor"]))

        keys = ["status", "d1_status", "d2_status", "d3_status", "days", "trips", "distinct_riders",
                "robust_z", "cusum", "sigma", "resid_whpkm", "speed_rpm_ratio", "ratio_drop_pct",
                "ratio_z", "whpkm", "avg_current_a"]
        sql_bikes = self.sql_status["bikes"]
        self.assertEqual(len(sql_bikes), len(by_bike))
        flagged = 0
        for sb in sql_bikes:
            py = energy_status(sorted(by_bike[sb["plate"]], key=lambda r: r["day"]), self.today, floor)
            got = {k: py[k] for k in keys}
            want = {k: (float(sb[k]) if isinstance(sb[k], (int, float)) and k not in ("days", "trips", "distinct_riders")
                        else sb[k]) for k in keys}
            self.assertEqual(got, want, sb["plate"])
            flagged += sb["status"] == "flag"
        self.assertGreaterEqual(flagged, 3)   # the comparison covered real flags, not only "ok"


if __name__ == "__main__":
    unittest.main()
