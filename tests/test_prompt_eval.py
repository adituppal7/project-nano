import unittest

from nano.evaluate import score, uncovered
from nano.grounding import ACTIONS
from nano.prompt import SYSTEM, clean, messages, render, view_v2, view_v4
from tests.test_grounding import GOOD_NOTE, INPUT


class Prompt(unittest.TestCase):
    def test_shape_is_system_then_example_pairs_then_the_input(self):
        ex = [{"input": INPUT, "note": GOOD_NOTE}] * 2
        m = messages(dict(INPUT, km=50), ex)
        self.assertEqual([x["role"] for x in m], ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(m[-1]["content"], render(dict(INPUT, km=50)))
        self.assertEqual(m[2]["content"], GOOD_NOTE)

    def test_system_prompt_carries_the_rules_and_every_action(self):
        for a in ACTIONS:
            self.assertIn(a, SYSTEM)
        for rule in ("km_over_allowance", "low_km_day", "Never calculate"):
            self.assertIn(rule, SYSTEM)

    def test_render_is_compact_and_keeps_key_order(self):
        r = render({"b": 1, "a": [1, 2]})
        self.assertEqual(r, '{"b":1,"a":[1,2]}')

    def test_v2_states_direction_in_words_and_drops_unknowns(self):
        inp = {"km": 32, "km_yesterday": None, "whpkm_change_pct": -51.4,
               "tyre_ratio_drop_pct": -3.3, "over55_pct": 0.9}
        self.assertEqual(render(inp, "v2"), '{"km":32,"energy_vs_baseline":"51.4% below",'
                                            '"tyre_ratio":"up 3.3%","moving_time_over_55kmph_pct":0.9}')
        v = view_v2(dict(inp, whpkm_change_pct=3.9, tyre_ratio_drop_pct=2.1))
        self.assertEqual((v["energy_vs_baseline"], v["tyre_ratio"]), ("3.9% above", "down 2.1%"))
        v = view_v2(dict(inp, whpkm_change_pct=0.0, tyre_ratio_drop_pct=0.0))
        self.assertEqual((v["energy_vs_baseline"], v["tyre_ratio"]), ("same", "unchanged"))
        self.assertEqual(render(inp, "v3"), render(inp, "v2"))   # v3 keeps v2's layout
        self.assertIn('"km_yesterday":null', render(inp, "v1"))   # v1 still reproducible
        with self.assertRaises(ValueError):
            render(inp, "v9")

    def test_v4_gives_comparison_service_and_fault_history_in_words(self):
        inp = dict(INPUT, km=88, km_avg_7d=56, days_since_service=11, service_overdue_days=0,
                   fault_events=6, fault_days_7d=2, reasons=["faults"],
                   limits=dict(INPUT["limits"], service_call_days=7))
        v = view_v4(inp)
        self.assertEqual((v["km_vs_7day_avg"], v["service"], v["fault_history"]),
                         ("well above", "11 days since the last, not overdue", "faults on 2 of the previous 7 days"))
        self.assertNotIn("service_overdue_days", v)
        self.assertEqual(view_v4(dict(inp, km=60))["km_vs_7day_avg"], "near")
        self.assertEqual(view_v4(dict(inp, service_overdue_days=3))["service"], "11 days since the last, 3 days overdue")
        # v2/v3 runs see the input they were trained on: no field added after them
        self.assertNotIn("service_call_days", render(inp, "v3"))
        self.assertNotIn("km_vs_7day_avg", render(inp, "v3"))
        self.assertIn("service_call_days", render(inp, "v4"))

    def test_clean_drops_preamble_and_trailing_chatter(self):
        raw = "Sure, here is the note:\n" + GOOD_NOTE + "\n\nLet me know if you need more."
        self.assertEqual(clean(raw), GOOD_NOTE)

    def test_clean_puts_back_missing_labels_but_never_words(self):
        status, why, action = GOOD_NOTE.splitlines()
        bare = "\n".join([status, why.replace("WHY: ", ""), action.replace("ACTION: ", "")])
        self.assertEqual(clean(bare), GOOD_NOTE)
        # a third line that is not an allowed action is left alone (the check then fails it)
        odd = "\n".join([status, why.replace("WHY: ", ""), "Call the rider about both"])
        self.assertEqual(clean(odd), odd)


class Evaluate(unittest.TestCase):
    def test_coverage_notices_a_note_that_skips_the_point(self):
        inp = dict(INPUT, reasons=["tyre_pressure", "over_allowance"])
        self.assertEqual(uncovered("STATUS: attention\nWHY: Rider did 38 km.\nACTION: tyre check", inp),
                         ["tyre_pressure"])
        self.assertEqual(uncovered(GOOD_NOTE, inp), [])   # info reasons are not required

    def test_score_counts_passes_and_invented_figures(self):
        rows = [{"input": INPUT, "note": GOOD_NOTE, "seconds": 1.0, "completion_tokens": 50},
                {"input": INPUT, "note": GOOD_NOTE.replace("2.4%", "9.9%"), "seconds": 2.0,
                 "completion_tokens": 50}]
        s = score(rows)
        self.assertEqual(s["pass_all_checks_pct"], 50.0)
        self.assertEqual(s["ungrounded_figures"], 1)
        self.assertEqual(s["tokens_per_second"], 33.3)
        self.assertEqual(s["pass_by_status"], {INPUT["status"]: "1/2"})
        self.assertEqual(s["false_claim_notes"], 1)   # "tyre ratio down 9.9%" is also a false claim


if __name__ == "__main__":
    unittest.main()
