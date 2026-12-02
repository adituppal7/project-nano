import json
import math
import unittest
from datetime import date, timedelta
from decimal import Decimal

from nano.features import build_inputs, pg_round
from nano.grounding import check_pair
from tests.synth import SCENARIOS, make_rows

LAST = date(2026, 9, 27)


def last_day_inputs(rows):
    return {e["input"]["bike"]: e["input"] for e in build_inputs(rows)
            if e["input"]["date"] == LAST.isoformat()}


class Rounding(unittest.TestCase):
    def test_half_away_from_zero_like_postgres(self):
        self.assertEqual(pg_round(2.5), Decimal("3"))
        self.assertEqual(pg_round(-2.5), Decimal("-3"))
        self.assertEqual(pg_round(0.125, 2), Decimal("0.13"))
        self.assertEqual(round(2.5), 2)   # why pg_round exists


class Scenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = make_rows(LAST)
        cls.last = last_day_inputs(cls.rows)

    def reasons(self, bike):
        return self.last[bike]["reasons"]

    def test_every_bike_gets_an_input(self):
        self.assertEqual(set(self.last), set(SCENARIOS))

    def test_healthy_control_is_quiet(self):
        self.assertEqual(self.last["EV-01"]["status"], "ok", self.reasons("EV-01"))

    def test_tyre_leak(self):
        self.assertIn("tyre_pressure", self.reasons("EV-02"))
        self.assertEqual(self.last["EV-02"]["status"], "attention")
        self.assertGreater(self.last["EV-02"]["tyre_ratio_drop_pct"], 2)

    def test_rolling_load(self):
        self.assertIn("rolling_load", self.reasons("EV-03"))

    def test_low_km_streak(self):
        self.assertIn("low_km_streak", self.reasons("EV-04"))
        self.assertGreaterEqual(self.last["EV-04"]["low_km_days"], 3)

    def test_dead_tracker(self):
        inp = self.last["EV-05"]
        self.assertIn("missing_data", inp["reasons"])
        self.assertEqual(inp["data"], "missing")
        self.assertIsNone(inp["km"])

    def test_new_faults(self):
        self.assertIn("new_faults", self.reasons("EV-06"))

    def test_new_rider(self):
        inp = self.last["EV-07"]
        self.assertIn("new_rider", inp["reasons"])
        self.assertLessEqual(inp["rider_tenure_days"], 1)

    def test_overspeed_below_the_ops_level_is_only_noted(self):
        # D1 flags 8% (its line is 5%); ops, 2026-10-22, act only from 10% or a 3-minute run
        self.assertIn("overspeed_watch", self.reasons("EV-08"))
        self.assertNotIn("overspeed", self.reasons("EV-08"))
        self.assertEqual(self.last["EV-08"]["over55_pct"], 8.0)

    def test_what_changed_since_yesterday(self):
        inp = self.last["EV-06"]
        self.assertEqual(inp["status_yesterday"], "ok")
        self.assertEqual(inp["new_reasons"], ["new_faults"])

    def test_detectors_warm_up_before_flagging(self):
        first_week = [e["input"] for e in build_inputs(self.rows)
                      if e["input"]["date"] < (LAST - timedelta(days=34)).isoformat()]
        self.assertTrue(first_week)
        for inp in first_week:
            self.assertNotIn("rolling_load", inp["reasons"])
            self.assertNotIn("tyre_pressure", inp["reasons"])

    def test_inputs_are_plain_json_numbers(self):
        for e in build_inputs(self.rows):
            json.dumps(e)   # no Decimal, no date objects
            for v in e["input"].values():
                if isinstance(v, float):
                    self.assertTrue(math.isfinite(v))


class InfoReasons(unittest.TestCase):
    """Reasons that fire on ordinary days are listed but never raise the status."""

    def last_day_with(self, bike, **changes):
        rows = make_rows(LAST)
        for r in rows:
            if r["fleet_code"] == bike and r["day"] == LAST:
                r.update(changes)
        return last_day_inputs(rows)[bike]

    def test_over_allowance_is_listed_but_status_stays_ok(self):
        inp = self.last_day_with("EV-01", km=185.0)
        self.assertIn("over_allowance", inp["reasons"])
        self.assertEqual(inp["km_over_allowance"], 45)
        self.assertEqual(inp["status"], "ok")

    def test_overspeed_needs_action_only_at_the_ops_level(self):
        brief = self.last_day_with("EV-01", over_lim_frac=0.012)
        self.assertIn("overspeed_watch", brief["reasons"])
        self.assertEqual(brief["status"], "ok")
        d1_only = self.last_day_with("EV-01", over_lim_frac=0.08)      # "no action needed, just note"
        self.assertIn("overspeed_watch", d1_only["reasons"])
        self.assertEqual(d1_only["status"], "ok")
        self.assertEqual(self.last_day_with("EV-01", over_lim_frac=0.12)["status"], "attention")
        long_run = self.last_day_with("EV-01", over_lim_frac=0.012, max_excursion_s=200)
        self.assertIn("overspeed", long_run["reasons"])

    def test_overuse_raises_watch_and_small_overage_is_not_listed(self):
        heavy = self.last_day_with("EV-01", km=225.0)                  # 85 over the allowance
        self.assertIn("overuse", heavy["reasons"])
        self.assertEqual(heavy["status"], "watch")
        small = self.last_day_with("EV-01", km=150.0)                  # 10 over: not worth a mention
        self.assertNotIn("over_allowance", small["reasons"])
        self.assertEqual(small["km_over_allowance"], 10)

    def test_rent_decides_whether_a_low_km_streak_is_chased(self):
        unknown = self.last_day_with("EV-04")                      # no rent data: as before
        self.assertIn("low_km_streak", unknown["reasons"])
        paid = self.last_day_with("EV-04", rent_overdue_days=0)    # "rent up to date: no need to call"
        self.assertIn("low_km_streak_paid", paid["reasons"])
        self.assertEqual((paid["status"], paid["rent_overdue_days"]), ("watch", 0))
        owed = self.last_day_with("EV-04", rent_overdue_days=2)
        self.assertTrue({"low_km_streak", "rent_overdue"} <= set(owed["reasons"]))
        self.assertEqual(owed["status"], "attention")

    def test_a_service_7_days_late_raises_watch(self):
        # ops, 2026-10-31: "service overdue by even 7 days should be raised with the rider"
        rows = make_rows(LAST)
        for r in rows:
            if r["fleet_code"] == "EV-01" and r["day"] == LAST:
                r["days_since_service"] = 14 + 7
        late = last_day_inputs(rows)["EV-01"]
        self.assertEqual((late["service_overdue_days"], late["status"]), (7, "watch"))
        self.assertIn("service_late", late["reasons"])
        for r in rows:
            if r["fleet_code"] == "EV-01" and r["day"] == LAST:
                r["days_since_service"] = 14 + 6
        self.assertEqual(last_day_inputs(rows)["EV-01"]["status"], "ok")

    def test_no_low_km_flags_in_a_new_riders_first_days(self):
        inp = self.last_day_with("EV-07", km=30.0)
        self.assertLess(inp["rider_tenure_days"], 3)
        self.assertFalse({"low_km_day", "distance_drop"} & set(inp["reasons"]))

    def test_a_single_day_under_70_is_watch_and_83_is_not_flagged(self):
        inp = self.last_day_with("EV-01", km=60.0)
        self.assertIn("low_km_day", inp["reasons"])
        self.assertEqual(inp["status"], "watch")
        self.assertNotIn("low_km_day", self.last_day_with("EV-01", km=83.0)["reasons"])

    def test_a_streak_at_the_riders_usual_level_is_minor(self):
        rows = make_rows(LAST)
        for r in rows:   # a rider who always does ~60 km
            if r["fleet_code"] == "EV-01":
                r["km"] = 60.0
        inp = last_day_inputs(rows)["EV-01"]
        self.assertIn("low_km_streak_usual", inp["reasons"])
        self.assertEqual(inp["status"], "watch")

    def test_a_streak_far_below_the_riders_usual_needs_attention(self):
        rows = make_rows(LAST)
        for r in rows:   # usually ~60 km, then 13 km today
            if r["fleet_code"] == "EV-01":
                r["km"] = 13.0 if r["day"] == LAST else 60.0
        inp = last_day_inputs(rows)["EV-01"]
        self.assertIn("low_km_streak", inp["reasons"])
        self.assertEqual(inp["status"], "attention")

    def test_a_streak_with_a_bike_problem_needs_attention(self):
        rows = make_rows(LAST)
        for r in rows:   # the tyre-leak bike, ridden ~60 km a day throughout
            if r["fleet_code"] == "EV-02":
                r["km"] = 60.0
        inp = last_day_inputs(rows)["EV-02"]
        self.assertIn("low_km_streak", inp["reasons"])
        self.assertEqual(inp["status"], "attention")

    def test_the_handover_day_is_not_a_low_km_day(self):
        inp = self.last_day_with("EV-01", km=30.0, rider_tenure_days=0)
        self.assertNotIn("low_km_day", inp["reasons"])

    def test_a_fault_spike_is_attention(self):
        inp = self.last_day_with("EV-01", fault_events=25)
        self.assertIn("fault_spike", inp["reasons"])
        self.assertEqual(inp["status"], "attention")


class NoLookAhead(unittest.TestCase):
    def test_a_day_reads_the_same_whatever_comes_after_it(self):
        rows = make_rows(LAST)
        full = {e["id"]: e["input"] for e in build_inputs(rows)}
        for cut in (LAST - timedelta(days=12), LAST - timedelta(days=3), LAST - timedelta(days=1)):
            truncated = [r for r in rows if r["day"] <= cut]
            for e in build_inputs(truncated):
                if e["input"]["date"] == cut.isoformat():
                    self.assertEqual(e["input"], full[e["id"]], e["id"])


class EndToEnd(unittest.TestCase):
    def test_a_note_written_from_the_input_passes_the_check(self):
        inp = last_day_inputs(make_rows(LAST))["EV-02"]
        note = (f"STATUS: {inp['status']}\n"
                f"WHY: GPS/RPM ratio down {inp['tyre_ratio_drop_pct']}% against its "
                f"{inp['limits']['baseline_window_days']}-day median, same rider, "
                f"{inp['km']} km today: likely low tyre pressure.\n"
                f"ACTION: tyre check")
        rep = check_pair(note, inp)
        self.assertTrue(rep.ok, [(m.text, m.status) for m in rep.ungrounded] + rep.format_problems)


if __name__ == "__main__":
    unittest.main()
