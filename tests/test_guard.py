import unittest

from nano.grounding import check_pair
from nano.guard import allowed_numbers, fallback_note, gate, next_allowed, prefixes
from tests.test_grounding import GOOD_NOTE, INPUT


def walk(text: str, allowed: set[str]) -> bool:
    """Would the guard let `text` be written, character by character?"""
    pre = prefixes(allowed)
    for i, ch in enumerate(text):
        digits, dot_ok, end_ok = next_allowed(text[:i], allowed, pre)
        if ch.isdigit():
            if ch not in digits:
                return False
        elif ch == ".":
            if not dot_ok:
                return False
        elif not end_ok:
            return False
    return next_allowed(text, allowed, pre)[2]


class Guard(unittest.TestCase):
    def test_allowed_numbers_are_input_values_and_their_roundings(self):
        a = allowed_numbers({"whpkm": 31.43, "km_change": -74, "flag": True, "x": None, "limits": {"km": 140}})
        self.assertEqual(a, {"31", "31.4", "31.43", "74", "140"})

    def test_only_input_numbers_can_be_written(self):
        a = {"33.6", "34", "116", "5", "0.9", "0"}
        for ok in ("energy 33.6 Wh/km.", "after 116 yesterday", "5% of time", "0.9%", "about 34.", "0 km"):
            self.assertTrue(walk(ok, a), ok)
        for bad in ("below its 0.5 threshold", "after 117 yesterday", "33.7 Wh/km", "11 km", "50 km"):
            self.assertFalse(walk(bad, a), bad)

    def test_a_sentence_full_stop_after_a_number_is_not_a_decimal_point(self):
        a = {"116", "33.6"}
        self.assertTrue(walk("Back to 116. Then 33.6.", a))
        self.assertFalse(walk("Back to 33. Then", a))      # "33" alone is not allowed

    def test_fallback_note_passes_every_check(self):
        for inp in (INPUT, dict(INPUT, status="attention", reasons=["overspeed", "over_allowance"],
                                km_over_allowance=13, km=153),
                    dict(INPUT, reasons=["tyre_pressure_watch", "distance_drop", "service_late"], service_overdue_days=9)):
            self.assertTrue(check_pair(fallback_note(inp), inp).ok, fallback_note(inp))

    def test_gate_keeps_a_good_note_and_replaces_an_invented_number(self):
        self.assertEqual(gate(GOOD_NOTE, INPUT), (GOOD_NOTE, []))
        shipped, why = gate(GOOD_NOTE.replace("2.4%", "9.9%"), INPUT)
        self.assertTrue(shipped.startswith("STATUS:") and "Automatic note" in shipped)
        self.assertTrue(any("9.9" in w for w in why))

    def test_gate_ships_a_note_whose_only_fault_was_a_missing_label(self):
        status, why, action = GOOD_NOTE.splitlines()
        shipped, replaced = gate("\n".join([status, why.replace("WHY: ", ""), action]), INPUT)
        self.assertEqual((shipped, replaced), (GOOD_NOTE, []))


if __name__ == "__main__":
    unittest.main()
