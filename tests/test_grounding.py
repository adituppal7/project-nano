import unittest

from nano.grounding import check, check_claims, check_format, check_pair

INPUT = {
    "bike": "EV-0007",
    "date": "2026-09-27",
    "status": "watch",
    "reasons": ["tyre_pressure_watch", "distance_drop"],
    "on_rent": True,
    "rider_changed": False,
    "riders_30d": 2,
    "km": 38,
    "km_yesterday": 112,
    "km_change": -74,
    "km_avg_7d": 104,
    "low_km_days": 3,
    "whpkm": 31.4,
    "whpkm_baseline": 27.9,
    "whpkm_change_pct": 12.5,
    "avg_current_a": 18.2,
    "tyre_ratio_drop_pct": 2.4,
    "over55_pct": 0.8,
    "longest_over60_s": 95,
    "max_motor_temp_c": 71,
    "fault_events": 0,
    "days_since_service": 41,
    "open_tickets": 1,
    "open_ticket_types": ["tyre"],
    "limits": {"km_allowance": 140, "low_km": 100, "overspeed_kmph": 55,
               "overspeed_long_kmph": 60, "avg_window_days": 7},
}

GOOD_NOTE = """STATUS: watch
WHY: 31.4 Wh/km against a 27.9 baseline (+12.5%), tyre ratio down 2.4%, no rider change: likely low tyre pressure. Distance fell from 112 to 38 km.
ACTION: tyre check"""


def bad(note, inp=INPUT):
    return [(m.text, m.status) for m in check(note, inp).ungrounded]


class Numbers(unittest.TestCase):
    def test_example_note_is_fully_grounded(self):
        rep = check_pair(GOOD_NOTE, INPUT)
        self.assertTrue(rep.ok, [(m.text, m.status) for m in rep.ungrounded] + rep.format_problems)
        self.assertEqual({m.value for m in rep.mentions},
                         {"31.4", "27.9", "12.5", "2.4", "112", "38"})

    def test_matched_field_is_reported(self):
        by_text = {m.text: m.matched for m in check(GOOD_NOTE, INPUT).mentions}
        self.assertEqual(by_text["31.4"], "whpkm")
        self.assertEqual(by_text["2.4"], "tyre_ratio_drop_pct")

    def test_invented_figure_is_caught(self):
        self.assertEqual(bad("Distance fell 66% on yesterday."), [("66", "ungrounded")])

    def test_nearest_field_is_suggested(self):
        m = check("Energy use is up 12.6%.", INPUT).ungrounded[0]
        self.assertEqual(m.nearest, "whpkm_change_pct=12.5")

    def test_rounding_is_allowed_but_not_approximation(self):
        inp = dict(INPUT, whpkm=31.43)
        self.assertEqual(bad("Running at 31.4 Wh/km.", inp), [])
        self.assertEqual(bad("Running at 31 Wh/km.", inp), [])
        self.assertEqual(bad("Running at 30 Wh/km.", inp), [("30", "ungrounded")])

    def test_rounding_is_half_up(self):
        # 12.5 rounds to 13, never to 12
        self.assertEqual(bad("Up 13%."), [])
        self.assertEqual(bad("Up 12%."), [("12", "ungrounded")])

    def test_sign_is_ignored(self):
        self.assertEqual(bad("Down 74 km on yesterday."), [])
        self.assertEqual(bad("A change of -74 km."), [])

    def test_unit_must_fit_the_field(self):
        # 2.4 exists only as a percentage
        self.assertEqual(bad("Only 2.4 km today."), [("2.4", "unit_mismatch")])
        self.assertEqual(bad("Motor peaked at 71°C."), [])
        self.assertEqual(bad("Motor peaked at 71 km."), [("71", "unit_mismatch")])

    def test_units_glued_to_the_number(self):
        self.assertEqual(bad("Only 38km, avg 18.2A."), [])
        self.assertEqual(bad("Longest run over 60 was 95s."), [])

    def test_constants_come_from_limits(self):
        self.assertEqual(bad("Above 55 km/h for 0.8% of moving time."), [])
        self.assertEqual(bad("Under the 7-day average of 104 km."), [])
        self.assertEqual(bad("Under 100 km for 3 days running."), [])

    def test_number_words(self):
        self.assertEqual(bad("Under 100 km for three days, across two riders."), [])
        self.assertEqual(bad("Under 100 km for four days."), [("four", "ungrounded")])
        self.assertEqual(bad("No one flagged it; one ticket is open."), [])

    def test_booleans_are_not_numbers(self):
        inp = {"status": "ok", "on_rent": True, "km": 50}
        self.assertEqual(bad("1 rider on the bike.", inp), [("1", "ungrounded")])

    def test_thousands_and_currency(self):
        inp = {"overdue_rs": 1200, "overdue_days": 3}
        self.assertEqual(bad("₹1,200 overdue for 3 days.", inp), [])
        self.assertEqual(bad("Rs1200 overdue.", inp), [])
        self.assertEqual(bad("₹1,300 overdue.", inp), [("1,300", "ungrounded")])

    def test_ranges_check_both_ends(self):
        # "3%": no percentage rounds to 3, and the only 3 is a day count
        self.assertEqual(bad("Tyre ratio down 2–3%."), [("3", "unit_mismatch")])

    def test_decimal_at_sentence_end(self):
        self.assertEqual(bad("Distance was 112."), [])


class NonNumbers(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(bad("Flagged on 27 Sep."), [])
        self.assertEqual(bad("Flagged on Sep 27th."), [])
        self.assertEqual(bad("Flagged on 2026-09-27."), [])
        self.assertEqual(bad("Flagged since 25 Sep."), [("25 Sep", "ungrounded")])

    def test_month_prefix_words_are_not_dates(self):
        self.assertEqual(bad("Energy decreased 12.5% then may 3 days."), [])

    def test_identifiers(self):
        self.assertEqual(bad("EV-0007 needs a look."), [])
        self.assertEqual(bad("D2 tripped on this bike."), [("D2", "ungrounded")])
        self.assertEqual(bad("Swap with AB12CD3456."), [("AB12CD3456", "ungrounded")])

    def test_clock_times(self):
        self.assertEqual(bad("Check it at 20:00."), [("20:00", "ungrounded")])
        self.assertEqual(bad("Check it by 8 pm today."), [("8 pm", "ungrounded")])


class Claims(unittest.TestCase):
    """Real numbers attached to the wrong claim: what the first baseline actually did."""

    def claims(self, why, **inp):
        from nano.grounding import check_claims
        return check_claims(f"STATUS: ok\nWHY: {why}\nACTION: none", dict(INPUT, **inp))

    def test_the_example_note_makes_no_false_claim(self):
        from nano.grounding import check_claims
        self.assertEqual(check_claims(GOOD_NOTE, INPUT), [])

    def test_overage_from_the_wrong_field(self):
        p = self.claims("139 km, 5 km over allowance.", km=139, km_change=-5, km_over_allowance=0)
        self.assertTrue(any("is 0, not 5" in x for x in p), p)

    def test_says_over_the_allowance_when_it_is_not(self):
        p = self.claims("Busy day, over the allowance.", km_over_allowance=0)
        self.assertIn("says over the allowance, but km_over_allowance is 0", p)
        self.assertEqual(self.claims("122 km, 0 over the allowance.", km=122, km_over_allowance=0), [])
        self.assertEqual(self.claims("122 km, not over the allowance.", km=122, km_over_allowance=0), [])

    def test_tyre_ratio_direction(self):
        p = self.claims("The tyre ratio is down 3.3%: a soft tyre.", tyre_ratio_drop_pct=-3.3)
        self.assertTrue(any("other way" in x for x in p), p)
        self.assertEqual(self.claims("The tyre ratio is up 3.3%.", tyre_ratio_drop_pct=-3.3), [])

    def test_fault_events_versus_fault_days(self):
        p = self.claims("3 low-level fault events, not a new pattern.", fault_events=0, fault_days_7d=3)
        self.assertTrue(any("fault events today is 0, not 3" in x for x in p), p)

    def test_energy_direction(self):
        p = self.claims("Energy 26.5 Wh/km, 19.0% above baseline.", whpkm_change_pct=-19.0)
        self.assertTrue(any("other way" in x for x in p), p)


class Format(unittest.TestCase):
    def test_good(self):
        self.assertEqual(check_format(GOOD_NOTE, INPUT), [])

    def test_preamble_is_rejected(self):
        note = "Here is the note for today.\n" + GOOD_NOTE
        self.assertIn("expected exactly", check_format(note, INPUT)[0])

    def test_status_must_match_input(self):
        note = GOOD_NOTE.replace("STATUS: watch", "STATUS: attention")
        self.assertIn("input says 'watch'", check_format(note, INPUT)[0])

    def test_action_must_be_on_the_list(self):
        note = GOOD_NOTE.replace("ACTION: tyre check", "ACTION: pump the tyres")
        self.assertIn("not one or two of", check_format(note, INPUT)[0])

    def test_up_to_two_different_actions(self):
        two = GOOD_NOTE.replace("ACTION: tyre check", "ACTION: tyre check, call rider")
        self.assertEqual(check_format(two, INPUT), [])
        for bad in ("tyre check, brake check, call rider", "none, call rider", "tyre check, tyre check"):
            note = GOOD_NOTE.replace("ACTION: tyre check", "ACTION: " + bad)
            self.assertIn("not one or two of", check_format(note, INPUT)[0], bad)

    def test_overuse_needs_a_call_to_the_rider(self):
        inp = dict(INPUT, reasons=["tyre_pressure_watch", "overuse"])
        self.assertIn("must include 'call rider'", check_format(GOOD_NOTE, inp)[0])
        two = GOOD_NOTE.replace("ACTION: tyre check", "ACTION: tyre check, call rider")
        self.assertEqual(check_format(two, inp), [])

    def test_rent_decides_the_low_km_action(self):
        low = dict(INPUT, reasons=["low_km_day"], km=38, status="watch")
        owed = GOOD_NOTE.replace("ACTION: tyre check", "ACTION: none")
        self.assertIn("must include 'call rider'", check_format(owed, dict(low, rent_overdue_days=3))[0])
        calls = GOOD_NOTE.replace("ACTION: tyre check", "ACTION: call rider")
        self.assertEqual(check_format(calls, dict(low, rent_overdue_days=3)), [])
        self.assertIn("ACTION is 'none'", check_format(calls, dict(low, rent_overdue_days=0))[0])
        self.assertEqual(check_format(owed, dict(low, rent_overdue_days=0)), [])

    def test_overdue_claims_read_their_subject(self):
        inp = dict(INPUT, service_overdue_days=0, rent_overdue_days=3)
        note = GOOD_NOTE.replace("no rider change", "rent is 3 days overdue")
        self.assertEqual(check_claims(note, inp), [])
        bad = GOOD_NOTE.replace("no rider change", "service is 3 days overdue")
        self.assertIn("days the service is overdue", check_claims(bad, inp)[0])

    def test_noted_only_matches_the_info_reasons(self):
        from nano.features import REASONS
        from nano.grounding import NOTED_ONLY
        self.assertEqual(NOTED_ONLY, {c for c, s in REASONS.items() if s == "info"})

    def test_small_overage_is_left_out_and_20_or_more_is_stated(self):
        said = GOOD_NOTE.replace("no rider change", "12 over the allowance")
        self.assertIn("leave it out", check_format(said, dict(INPUT, km_over_allowance=12))[0])
        self.assertEqual(check_format(GOOD_NOTE, dict(INPUT, km_over_allowance=12)), [])
        self.assertIn("WHY must say so", check_format(GOOD_NOTE, dict(INPUT, km_over_allowance=25))[0])

    def test_action_must_fit_status(self):
        inp = dict(INPUT, status="attention")
        note = GOOD_NOTE.replace("watch", "attention").replace("tyre check", "none")
        self.assertIn("ACTION is 'none'", check_format(note, inp)[0])

    def test_overage_must_be_mentioned(self):
        inp = dict(INPUT, km=176, km_over_allowance=36)
        quiet = GOOD_NOTE.replace("Distance fell from 112 to 38 km.", "Distance was 176 km.")
        self.assertIn("36 km over the allowance", check_format(quiet, inp)[0])
        said = GOOD_NOTE.replace("Distance fell from 112 to 38 km.", "176 km, 36 over the allowance.")
        self.assertEqual(check_format(said, inp), [])

    def test_low_km_must_be_mentioned(self):
        inp = dict(INPUT, reasons=["low_km_day"], km=83)
        quiet = GOOD_NOTE.replace("Distance fell from 112 to 38 km.", "Rider is fine.")
        self.assertIn("give today's km", check_format(quiet, inp)[0])
        said = GOOD_NOTE.replace("Distance fell from 112 to 38 km.", "Only 83 km today.")
        self.assertEqual(check_format(said, inp), [])

    def test_why_length_band(self):
        note = "STATUS: watch\nWHY: Tyre low.\nACTION: tyre check"
        self.assertIn("WHY is 2 words", check_format(note, INPUT)[0])

    def test_each_bike_action_needs_its_signal(self):
        faults = dict(INPUT, reasons=["new_faults"], fault_events=3, fault_days_7d=0, open_ticket_types=[])
        brakes = GOOD_NOTE.replace("ACTION: tyre check", "ACTION: brake check")      # round 2: "wrong"
        self.assertIn("nothing in the input points to it", check_format(brakes, faults)[0])
        sparks = GOOD_NOTE.replace("ACTION: tyre check", "ACTION: electrical check")
        self.assertEqual(check_format(sparks, faults), [])
        no_reason = dict(INPUT, reasons=["distance_drop"], open_ticket_types=[])
        self.assertEqual(check_format(GOOD_NOTE, dict(no_reason, tyre_ratio_drop_pct=3.5)), [])   # soft, not yet flagged
        self.assertIn("points to it", check_format(GOOD_NOTE, dict(no_reason, tyre_ratio_drop_pct=-4.9))[0])
        self.assertEqual(check_format(GOOD_NOTE, dict(no_reason, open_ticket_types=["tyre"])), [])

    def test_a_service_7_days_late_is_raised_with_the_rider(self):
        late = dict(INPUT, service_overdue_days=9)
        probs = check_format(GOOD_NOTE, late)
        self.assertTrue(any("WHY must say so" in p for p in probs) and any("'call rider'" in p for p in probs))
        said = GOOD_NOTE.replace("no rider change", "service is 9 days overdue").replace(
            "ACTION: tyre check", "ACTION: tyre check, call rider")
        self.assertEqual(check_format(said, late), [])

    def test_a_short_service_delay_is_left_out_unless_something_is_done(self):
        short = dict(INPUT, service_overdue_days=3)
        said = GOOD_NOTE.replace("no rider change", "service is 3 days overdue")    # round 2: "needs a fix"
        self.assertIn("nothing is done about it", check_format(said, short)[0])
        booked = said.replace("ACTION: tyre check", "ACTION: tyre check, book service")
        self.assertEqual(check_format(booked, short), [])
        self.assertEqual(check_format(GOOD_NOTE, short), [])

    def test_an_overdue_span_stops_at_the_other_subject(self):
        inp = dict(INPUT, rent_overdue_days=0, service_overdue_days=8)
        note = GOOD_NOTE.replace("no rider change", "rent up to date, service 8 days overdue")
        self.assertEqual(check_claims(note, inp), [])


class Reasoning(unittest.TestCase):
    """Claims with no new number in them: what round 2 of the blind rating caught (2026-10-31)."""

    def why(self, text, **changes):
        note = f"STATUS: watch\nWHY: {text}\nACTION: tyre check"
        return check_claims(note, dict(INPUT, **changes))

    def test_comparison_with_the_7_day_average_must_be_true(self):
        self.assertEqual(self.why("38 km today, well below its 7-day average of 104, so check the tyre."), [])
        for wrong in ("38 km today, in line with its 7-day average of 104.", "38 km today, above the average of 104.",
                      "38 km today, near this bike's 7-day average of 104."):
            self.assertIn("is well below the 7-day average", self.why(wrong)[0], wrong)
        self.assertEqual(self.why("99 km today, near its 7-day average of 104.", km=99), [])
        self.assertIn("is near the 7-day average", self.why("99 km, well below its average.", km=99)[0])

    def test_first_in_a_week_needs_a_clean_week(self):
        self.assertEqual(self.why("6 fault events today, the first in a week.", fault_events=6, fault_days_7d=0), [])
        self.assertIn("faults were on 2 of the previous 7 days",
                      self.why("6 fault events today, the first in a week.", fault_events=6, fault_days_7d=2)[0])

    def test_phrases_the_input_cannot_back(self):
        for text in ("Tracker silent: call the rider and recover the bike.", "Close to the flag; mention it early.",
                     "32 fault events, the most in a day.", "The new rider is the source of the faults."):
            self.assertTrue(self.why(text), text)

    def test_a_cause_of_low_km_needs_a_low_km_day(self):
        text = "Tyre ratio down 2.4%: a soft tyre may be holding the rider back."
        self.assertEqual(self.why(text), [])                                      # distance_drop is a low-km reason
        self.assertIn("not a low-km day", self.why(text, reasons=["tyre_pressure_watch"])[0])

    def test_the_tyre_is_not_normal_when_the_ratio_moved(self):
        self.assertIn("the tyre ratio is", self.why("Tyre ratio is normal, energy up 12.5%.")[0])   # tyre reason
        self.assertIn("up 9.4%", self.why("Tyre ratio is normal.", reasons=[], tyre_ratio_drop_pct=-9.4)[0])
        self.assertEqual(self.why("Tyre ratio is normal.", reasons=[], tyre_ratio_drop_pct=-1.4), [])


if __name__ == "__main__":
    unittest.main()
