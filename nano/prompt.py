"""The one prompt format: same for the baseline, the teacher, training and the nightly run.

The brief's warning: a prompt that differs between training and inference is
the most common reason a fine-tune "doesn't work". So it is built here and
nowhere else, and PROMPT_VERSION is recorded with every output.

    messages(inp, examples) -> chat messages:
        system: SYSTEM
        user: <example input JSON>   assistant: <example note>     (x len(examples))
        user: <this bike-day's input JSON>
"""
from __future__ import annotations

import json

from nano.grounding import (ACTIONS, MAX_ACTIONS, OVERAGE_MENTION_KM, SERVICE_CALL_DAYS, WHY_MAX_WORDS, WHY_MIN_WORDS,
                            km_vs_avg, parse_actions)

PROMPT_VERSION = "v4"   # the default; every output records the version it was made with
VERSIONS = ("v1", "v2", "v3", "v4")   # v1 raw JSON; v2 view_v2; v3 view_v2 + the 2026-10-22 ops rules (SYSTEM_V3);
                                      # v4 view_v4 + SYSTEM_V4 (round 2 of the blind rating, 2026-10-31)

SYSTEM = f"""You write the daily note for one electric bike in a delivery fleet, for the operations team.

You get one bike-day as JSON. Code has already computed every number and decided the status. Your job is to explain it.

Write exactly three lines and nothing else:
STATUS: <copy "status" from the input exactly>
WHY: <one or two sentences, {WHY_MIN_WORDS} to {WHY_MAX_WORDS} words>
ACTION: <one of: {", ".join(ACTIONS)}>

Rules:
- Use only numbers that appear in the input. Never calculate, estimate or invent a number.
- Lead with what matters most: the items in "reasons", most serious first.
- If km_over_allowance is above 0, say how many km over the allowance the rider was and flag it for the rider. Never call that a normal day.
- If reasons include low_km_day, low_km_streak or low_km_streak_usual, give today's km.
- If data is "partial" or "missing", say so: low km on such a day may be a tracker gap.
- Plain words for ops. Do not use detector names (D1, D2), reason codes or field names.
- ACTION: "none" when status is ok; never "none" when status is attention; "check tracker" when status is no_data.
- When the bike itself may be the cause (tyre, faults, a ticket), the action is for the bike, not "call rider"."""

# Ops decisions from the blind rating, 2026-10-22: overage only from OVERAGE_MENTION_KM,
# overuse needs a call, up to two actions. v1/v2 keep SYSTEM so old runs stay reproducible.
SYSTEM_V3 = f"""You write the daily note for one electric bike in a delivery fleet, for the operations team.

You get one bike-day as JSON. Code has already computed every number and decided the status. Your job is to explain it.

Write exactly three lines and nothing else:
STATUS: <copy "status" from the input exactly>
WHY: <one or two sentences, {WHY_MIN_WORDS} to {WHY_MAX_WORDS} words>
ACTION: <one or {MAX_ACTIONS} of: {", ".join(ACTIONS)}; two are separated by a comma>

Rules:
- Use only numbers that appear in the input. Never calculate, estimate or invent a number.
- Lead with what matters most: the items in "reasons", most serious first.
- If reasons include over_allowance, say how many km over the allowance the rider was and flag it for the rider. Under {OVERAGE_MENTION_KM} km over, leave the overage out.
- If reasons include overuse, say the rider is overusing the bike and put "call rider" in ACTION.
- If reasons include low_km_day, low_km_streak, low_km_streak_usual or low_km_streak_paid, give today's km.
- Low km and rent_overdue_days above 0: say the rent is overdue and put "call rider" in ACTION. Low km with rent up to date (0) and nothing else to do: note it, ACTION "none".
- If data is "partial" or "missing", say so: low km on such a day may be a tracker gap.
- Plain words for ops. Do not use detector names (D1, D2), reason codes or field names.
- ACTION: "none" on its own when status is ok; never "none" when status is attention; include "check tracker" when status is no_data. Add a second action only when two different things need doing, e.g. "tyre check, call rider".
- When the bike itself may be the cause (tyre, faults, a ticket), the first action is for the bike."""

# Round 2 of the blind rating, 2026-10-31: ops sent under half of the model notes; the misses were
# claims without a new number (km "in line with" an average it was 57% above, "the first in a
# week", a guessed cause). v4 gives those facts in words (view_v4) and says what not to guess.
# Written tight: SYSTEM_V3 plus these rules came to 601 tokens and pushed 70% of the training
# examples past max_len 1024 (train_lora --dry-run kept 327 of 1,097). Same rules, fewer words.
SYSTEM_V4 = f"""You write the daily note for one electric bike in a delivery fleet, for the operations team.

You get one bike-day as JSON. Code has already computed every number and decided the status. Your job is to explain it.

Write exactly three lines and nothing else:
STATUS: <copy "status" from the input exactly>
WHY: <one or two sentences, {WHY_MIN_WORDS} to {WHY_MAX_WORDS} words>
ACTION: <one or {MAX_ACTIONS} of: {", ".join(ACTIONS)}; two are separated by a comma>

Rules:
- Use only numbers in the input; never calculate or invent one. Say only what the input shows: no guessed causes, no "recover the bike", "lost", "the most" or "mention it".
- Lead with the reasons, most serious first, in plain words: no detector names, reason codes or field names.
- over_allowance: say how many km over the allowance and flag it for the rider; under {OVERAGE_MENTION_KM} km over, leave it out. overuse: say so and call the rider.
- Low km: give today's km. Rent overdue: say so and call the rider. Rent up to date and nothing else to do: ACTION "none".
- Service {SERVICE_CALL_DAYS}+ days overdue: say how many days and call the rider; under {SERVICE_CALL_DAYS}, leave it out.
- Compare today's km with the 7-day average only in the words of km_vs_7day_avg. Say "first in a week" only when fault_history does.
- Partial or missing data: say so; low km may be a tracker gap.
- ACTION: "none" alone when status is ok; never "none" when attention; "check tracker" when no_data. A second action only for a second need, bike first. tyre check needs a tyre reason or the ratio down 3%+, brake check an energy or load reason, electrical check faults, check tracker missing or partial data."""


def view_v2(inp: dict, keep_later: bool = False) -> dict:
    """v2: the same facts, laid out so a small model copies them the right way round.

    r16 (trained on v1) wrote "tyre ratio down 3.3%" for tyre_ratio_drop_pct -3.3
    (the ratio went UP), "energy up" for a negative change, "0 yesterday" for a
    null km_yesterday, and gave the tyre figure as the time over 55 km/h. The
    training notes said "tyre ratio down" 51 times and "up" 3 times, "energy up"
    20 times and "down" never: the model learned the phrase, not the sign. So v2
    states direction in words, leaves unknown (null) fields out, and names the
    speed figure the way notes say it. Everything else, and the order, is v1's.
    The grounding check still reads the input itself, not this view.
    """
    out = {}
    for k, v in inp.items():
        if v is None:
            continue
        if k == "limits" and not keep_later:
            v = {a: b for a, b in v.items() if a not in _LATER}
        if k == "tyre_ratio_drop_pct":
            out["tyre_ratio"] = f"down {v}%" if v > 0 else f"up {-v}%" if v < 0 else "unchanged"
        elif k == "whpkm_change_pct":
            out["energy_vs_baseline"] = f"{v}% above" if v > 0 else f"{-v}% below" if v < 0 else "same"
        elif k == "over55_pct":
            out["moving_time_over_55kmph_pct"] = v
        else:
            out[k] = v
    return out


# Fields the input gained after v3 was trained: the older views leave them out, so v2/v3 runs
# see exactly the input they were trained on.
_LATER = {"service_call_days"}


def view_v4(inp: dict) -> dict:
    """v4: view_v2, plus the three facts round 2 caught the models getting wrong, in words.

    km_vs_7day_avg   "88 km, in line with its average of 56" (57% above): the word to use
    service          "serviced 11 days ago" written as "11 days overdue": one phrase for both
    fault_history    "the first in a week" with faults on 2 of the previous 7 days
    """
    out = {}
    for k, v in view_v2(inp, keep_later=True).items():
        if k == "service_overdue_days":
            continue
        if k == "days_since_service":
            over = inp.get("service_overdue_days") or 0
            out["service"] = f"{v} days since the last" + (f", {over} days overdue" if over else ", not overdue")
            continue
        out[k] = v
        if k == "km_avg_7d" and km_vs_avg(inp.get("km"), v):
            out["km_vs_7day_avg"] = km_vs_avg(inp.get("km"), v)
        if k == "fault_days_7d" and (inp.get("fault_events") or 0) > 0:
            out["fault_history"] = ("first fault events in a week" if v == 0 and "new_faults" in inp["reasons"]
                                    else f"faults on {v} of the previous 7 days")
    return out


def render(inp: dict, version: str = PROMPT_VERSION) -> str:
    """The input as the model sees it: compact JSON, keys in the builder's fixed order."""
    if version not in VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}")
    if version == "v1":
        view = {k: ({a: b for a, b in v.items() if a not in _LATER} if k == "limits" else v)
                for k, v in inp.items() if k not in _LATER}
    else:
        view = view_v4(inp) if version == "v4" else view_v2(inp)
    return json.dumps(view, ensure_ascii=False, separators=(",", ":"))


def messages(inp: dict, examples: list[dict] = (), version: str = PROMPT_VERSION) -> list[dict]:
    """Chat messages for one bike-day. `examples` are {"input", "note"} pairs (few-shot)."""
    system = {"v4": SYSTEM_V4, "v3": SYSTEM_V3}.get(version, SYSTEM)
    out = [{"role": "system", "content": system}]
    for ex in examples:
        out.append({"role": "user", "content": render(ex["input"], version)})
        out.append({"role": "assistant", "content": ex["note"].strip()})
    out.append({"role": "user", "content": render(inp, version)})
    return out


def clean(text: str) -> str:
    """Model output -> note: drop anything before STATUS: and after the ACTION line, and put
    back a WHY: / ACTION: label the model left off.

    Labels only, never words: a three-line note whose second line has no label gets
    "WHY: ", and a bare third line gets "ACTION: " only if it is exactly one of the
    allowed actions. Measured 2026-10-11: the 3B adapter served on a Q4_K_M base
    dropped the WHY: label in 20 of 256 notes while the sentence itself was fine.
    """
    t = text.strip()
    i = t.find("STATUS:")
    if i > 0:
        t = t[i:]
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    for k, ln in enumerate(lines):
        if ln.startswith("ACTION:"):
            lines = lines[:k + 1]
            break
    if len(lines) == 3 and lines[0].startswith("STATUS:") and (
            lines[2].startswith("ACTION:") or parse_actions(lines[2]) is not None):
        if not lines[1].startswith("WHY:"):
            lines[1] = "WHY: " + lines[1]
        if not lines[2].startswith("ACTION:"):
            lines[2] = "ACTION: " + lines[2]
    return "\n".join(lines)
