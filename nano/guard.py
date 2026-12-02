"""Hard block on invented numbers, and the last gate before a note ships.

Two layers, because each catches what the other cannot:

1. While the model writes (constrained decoding). Qwen's tokenizer writes every
   digit as its own token, so "116" is "1", "1", "6". Before each token, look at
   the number being written so far and allow only digits that keep it on the
   way to a number that is in the input, and only let the number END once it is
   a complete one. "below its 0.5 threshold" cannot be written if no 0.5 (or
   0.47, which rounds to it) is in the input. This module has the pure logic;
   tools/numguard.py turns it into a mask over the vocabulary.

   It cannot know what a number is attached to, and measured on v2up2-seed1
   (2026-10-10) that is exactly what happens: of 12 notes with an invented
   figure, the guard changed 9, and NONE became right. "below its 0.5
   threshold" became "below its 0.0 threshold" (0.0 is in the input, so it now
   PASSES every check), "7-day average of 1" became "18-day average of 140".
   The rest are real numbers with the wrong unit ("limit of 70°C", 70 being a
   km limit), which the check still catches. Blocking the number does not
   remove the model's wish to state a threshold that does not exist; it hides
   it. So constrained decoding stays an experiment (eval --guard), and the
   hard guarantee is layer 2.

2. Before the note ships (gate): THE hard block. Any note that fails the full check (an
   ungrounded figure, a false claim, a broken rule) is replaced by a plain
   template note built from the same input, which passes the check by
   construction. Ops never sees an invented number; the fallback rate says how
   often the model needed rescuing.

Matches nano/grounding.py: numeric leaves of the input, signs ignored, any
rounding half-up to fewer decimals ("31.43" allows 31.43, 31.4 and 31).
"""
from __future__ import annotations

import re

from nano.features import REASONS
from nano.grounding import LOW_KM_REASONS, OVERAGE_MENTION_KM, SERVICE_CALL_DAYS, _facts, _round, check_pair
from nano.prompt import clean

DIGITS = "0123456789"
_RUN = re.compile(r"(?<![\d.])(\d+(?:\.\d*)?)$")


def allowed_numbers(inp: dict) -> set[str]:
    """Every way a number from the input may be written: abs value, rounded to 0..its own dp."""
    out = set()
    for _, v in _facts(inp)[0]:
        a = abs(v)
        dp = max(0, -a.as_tuple().exponent)
        out.update(str(_round(a, d)) for d in range(dp + 1))
    return out


def prefixes(allowed: set[str]) -> set[str]:
    return {s[:i] for s in allowed for i in range(1, len(s) + 1)}


def next_allowed(tail: str, allowed: set[str], pre: set[str]) -> tuple[set[str], bool, bool]:
    """Given the text written so far: (digits that may come next, may '.' come next,
    may anything else come next). Outside a number everything is open except digits
    that cannot start an allowed number."""
    m = _RUN.search(tail)
    if not m:
        return {d for d in DIGITS if d in pre}, True, True
    run = m.group(1)
    digits = {d for d in DIGITS if run + d in pre}
    if run.endswith("."):            # "33." : a decimal point, or the end of a sentence
        return digits, False, run[:-1] in allowed
    if "." in run:                   # "33.5"
        return digits, run in allowed, run in allowed
    return digits, run + "." in pre or run in allowed, run in allowed


# ----------------------------------------------------------------------------
# the gate
# ----------------------------------------------------------------------------
_PHRASE = {
    "missing_data": "no data received today",
    "partial_data": "CAN or distance data missing today",
    "overspeed": "overspeed flag",
    "tyre_pressure": "tyre pressure flag",
    "tyre_pressure_watch": "tyre ratio on watch",
    "rolling_load": "energy use persistently above normal",
    "rolling_load_watch": "energy use drifting up",
    "habitual_overload": "habitual overload",
    "overload_watch": "load trending up",
    "low_km_streak": "{low_km_days} days running under 100 km",
    "low_km_streak_usual": "{low_km_days} days running under 100 km, usual for this rider",
    "low_km_streak_paid": "{low_km_days} days running under 100 km, rent up to date",
    "low_km_day": "a very low km day",
    "overuse": "heavy overuse of the bike",
    "distance_drop": "distance well below the 7-day average",
    "new_faults": "first fault events in a week",
    "fault_spike": "a fault spike",
    "urgent_ticket": "an urgent open ticket",
    "open_ticket": "an open ticket",
    "service_overdue": "service {service_overdue_days} days overdue",
    "service_late": "service {service_overdue_days} days overdue",
    "new_rider": "a new rider",
}
_ACTION = {  # first raising reason -> action
    "missing_data": "check tracker", "partial_data": "check tracker", "overspeed": "call rider",
    "tyre_pressure": "tyre check", "tyre_pressure_watch": "tyre check", "rolling_load": "brake check",
    "rolling_load_watch": "brake check", "habitual_overload": "call rider", "overload_watch": "call rider",
    "low_km_streak": "call rider", "low_km_streak_usual": "call rider", "low_km_streak_paid": "call rider",
    "low_km_day": "call rider",
    "distance_drop": "call rider", "new_faults": "electrical check", "fault_spike": "electrical check",
    "urgent_ticket": "book service", "open_ticket": "book service", "service_overdue": "book service",
    "service_late": "call rider",
    "new_rider": "call rider", "overuse": "call rider",
}


def fallback_note(inp: dict) -> str:
    """A plain note from the input alone: every figure copied, every rule met."""
    status = inp["status"]
    raising = [c for c in inp["reasons"] if REASONS[c] != "info"]
    parts = [_PHRASE[c].format(**inp) for c in raising if c in _PHRASE]
    # at most four, but a service SERVICE_CALL_DAYS+ late must be stated (check_format)
    svc = [p for c, p in zip([c for c in raising if c in _PHRASE], parts) if c in ("service_late", "service_overdue")]
    parts = parts[:4] if not svc or svc[0] in parts[:4] else parts[:3] + svc
    why = "Automatic note: " + (", ".join(parts) if parts else "nothing raised today") + "."
    if inp.get("km") is not None:
        why += f" {inp['km']} km today"
        if (inp.get("km_over_allowance") or 0) >= OVERAGE_MENTION_KM:
            why += f", {inp['km_over_allowance']} over the allowance: flag it to the rider"
        why += "."
    if status == "ok":
        action = "none"
    elif status == "no_data":
        action = "check tracker"
    else:
        rent = inp.get("rent_overdue_days")
        low = [c for c in raising if c in LOW_KM_REASONS]
        acts = list(dict.fromkeys(_ACTION[c] for c in raising if c in _ACTION and not (c in low and rent == 0)))
        if low and rent:
            why = why[:-1] + f"; rent {rent} days overdue."
        late = (inp.get("service_overdue_days") or 0) >= SERVICE_CALL_DAYS
        if ("overuse" in raising or (low and rent) or late) and "call rider" not in acts[:2]:
            acts = (acts[:1] + ["call rider"]) if acts else ["call rider"]
        action = ", ".join(acts[:2]) or "none"
    return f"STATUS: {status}\nWHY: {why}\nACTION: {action}"


def gate(note: str, inp: dict) -> tuple[str, list[str]]:
    """(the note to ship, why the model's note was replaced; empty if it was not).
    The note is cleaned first (nano.prompt.clean: stray text, missing labels)."""
    note = clean(note)
    rep = check_pair(note, inp)
    if rep.ok:
        return note, []
    why = [f"ungrounded {m.kind} '{m.text}'" for m in rep.ungrounded] + rep.format_problems
    return fallback_note(inp), why
