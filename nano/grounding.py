"""The grounding check: every figure in a note must come from its input.

    python -m nano.grounding pairs.jsonl           # one {"id","input","note"} per line
    python -m nano.grounding --input in.json --note note.txt
    python -m nano.grounding pairs.jsonl --json    # machine-readable results

Exit status is 1 when any note has an ungrounded figure or breaks the format,
so it can gate a training run or a nightly job.

What counts as a figure
-----------------------
* numbers: 38, 31.4, 1,200, .5, ₹1,200, 12.5%, 38km, 3rd
* number words: two .. ninety-nine, hundred ("one" is skipped: "one of", "no one")
* dates: 2026-09-27, 27 Sep, Sep 27th, 27 September 2026
* clock times: 20:00, 8 pm
* identifiers: any token mixing letters and digits (EV-0007, D2, AB12CD3456)

How a number is matched
-----------------------
Against every numeric leaf of the input JSON, recursively (booleans are not
numbers). A mention matches a value when the value, rounded half-up to the
mention's own decimal places, equals it: input 31.43 grounds "31.4" and "31",
not "30". Signs are ignored, because "down 74 km" and km_change = -74 state
the same fact; whether the direction word is right is not checked here.

A unit after the number narrows the candidates to input keys of that kind:
"2.4 km" must match a km field, so a 2.4 that exists only as a percentage is
reported as a unit mismatch, not accepted by coincidence. Unitless numbers may
match any field.

Dates must equal a date string in the input; identifiers must appear inside
an input string; clock times must appear verbatim. Anything else is reported.

Known gaps, on purpose: direction words (up/down), comparisons ("higher than
yesterday") and non-numeric claims are not checked. Those belong to the blind
ops rating, not to an automated check.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

# --------------------------------------------------------------------------
# Output format. DRAFT until ops signs off in week 1.
# --------------------------------------------------------------------------
STATUSES = ("attention", "watch", "ok", "no_data")
ACTIONS = ("none", "tyre check", "brake check", "battery check", "electrical check",
           "call rider", "check tracker", "book service")
WHY_MIN_WORDS = 6
WHY_MAX_WORDS = 45
MAX_ACTIONS = 2               # ops, 2026-10-22: "tyre check and call rider", "check tracker and call rider"
LOW_KM_REASONS = {"low_km_day", "low_km_streak", "low_km_streak_usual", "low_km_streak_paid", "distance_drop"}
NOTED_ONLY = {"overspeed_watch", "over_allowance", "faults", "rent_overdue"}   # = the "info" reasons in nano.features
OVERAGE_MENTION_KM = 20       # ops, 2026-10-22: under this, the overage is not worth a mention
SERVICE_CALL_DAYS = 7         # ops, 2026-10-31: "service overdue by even 7 days should be raised with the rider"
NEAR_AVG_PCT = 15             # "near / in line with the 7-day average": within this many % (round 2: 4% and 15% sent, 33% wrong)
FAR_AVG_PCT = 25              # "well / far above or below it": at least this far
# The signal that justifies each bike action. Round 2 (2026-10-31) marked "check the tyre and
# the brakes" on a fault day, and "check the tracker and tyre" with no tyre reading, wrong.
ACTION_SUPPORT = {
    "tyre check": ({"tyre_pressure", "tyre_pressure_watch"}, "tyre"),
    "brake check": ({"rolling_load", "rolling_load_watch", "habitual_overload", "overload_watch"}, "brake"),
    "electrical check": ({"new_faults", "faults", "fault_spike"}, "electrical"),
    "battery check": (set(), "battery"),
    "check tracker": ({"missing_data", "partial_data"}, None),
}


def km_vs_avg(km, avg) -> str | None:
    """Today's km against the 7-day average, in the words a note may use (prompt v4 shows it)."""
    if km is None or not avg:
        return None
    d = (Decimal(str(km)) - Decimal(str(avg))) / Decimal(str(avg)) * 100
    if abs(d) <= NEAR_AVG_PCT:
        return "near"
    if d >= FAR_AVG_PCT:
        return "well above"
    if d <= -FAR_AVG_PCT:
        return "well below"
    return "above" if d > 0 else "below"


def parse_actions(text: str) -> list[str] | None:
    """'tyre check, call rider' -> ['tyre check', 'call rider']; None if it is not one or
    two different actions from ACTIONS ('none' only on its own)."""
    parts = [p.strip() for p in re.split(r",|\+|\band\b", text.strip()) if p.strip()]
    if not 1 <= len(parts) <= MAX_ACTIONS or len(set(parts)) != len(parts):
        return None
    if any(p not in ACTIONS for p in parts) or ("none" in parts and len(parts) > 1):
        return None
    return parts

# --------------------------------------------------------------------------
# patterns
# --------------------------------------------------------------------------
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
# Capitalised month names, whole words only: a loose "dec[a-z]*" reads
# "decreased 5" as 5 Dec, and a lowercase "may 3" is usually the verb.
_MON = (r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
        r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?![a-z])\.?")
_ORD = r"(?:st|nd|rd|th)?"
_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "ymd"),
    (re.compile(rf"\b(\d{{1,2}}){_ORD}\s+{_MON}(?:,?\s+(\d{{4}}))?\b"), "dmy"),
    (re.compile(rf"\b{_MON}\s+(\d{{1,2}}){_ORD}(?:,?\s+(\d{{4}}))?\b"), "mdy"),
]
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?|\b\d{1,2}\s*[ap]\.?m\.?(?![a-z])", re.I)
_TOKEN = re.compile(r"(?<![\w-])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![\w-])")
_UNIT_WORDS = (r"km|kms|kmph|kmh|wh|w|h|hr|hrs|hours?|d|days?|weeks?|s|secs?|seconds?|"
               r"mins?|minutes?|a|amps?|v|volts?|c|x|st|nd|rd|th|riders?|trips?|"
               r"tickets?|faults?|pct|percent")
_NUMBER_WITH_UNIT = re.compile(rf"^\d+(?:\.\d+)?-?(?:{_UNIT_WORDS})$", re.I)
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)")
_CURRENCY_BEFORE = re.compile(r"(₹|\brs\.?|\binr)\s*[-+−]?$", re.I)
# Longest alternatives first. Single-letter units are case-sensitive: "18.2 A"
# is amps, "3 a day" is not.
_UNIT_AFTER = re.compile(
    r"^\s*-?\s*(?P<u>%|per\s?cent\b|percent\b|km/hr?\b|kmph\b|kmh\b|wh/km\b|kms?\b|wh\b|"
    r"°\s?c\b|degrees?\b|(?-i:C)\b|seconds?\b|secs?\b|s\b|minutes?\b|mins?\b|hours?\b|"
    r"hrs?\b|h\b|days?\b|d\b|weeks?\b|amps?\b|(?-i:A)\b|volts?\b|(?-i:V)\b|"
    r"fault\s+events?\b|faults?\b|tickets?\b|riders?\b|trips?\b|st\b|nd\b|rd\b|th\b|"
    r"x\b|times\b)", re.I)

_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_WORD_NUMBER = re.compile(
    r"\b(?:(?P<tens>twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:[-\s](?P<unit>one|two|three|four|five|six|seven|eight|nine)\b)?"
    r"|(?P<small>zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)|(?P<hundred>hundred))\b",
    re.I)


def _family(unit: str | None) -> str | None:
    """Map a unit as written to the kind of input field it must match."""
    if unit is None:
        return None
    u = re.sub(r"\s+", " ", unit).lower()
    if u in ("%", "percent", "per cent", "percent"):
        return "pct"
    if u in ("km", "kms"):
        return "km"
    if u in ("km/h", "km/hr", "kmph", "kmh"):
        return "kmph"
    if u == "wh/km":
        return "whpkm"
    if u == "wh":
        return "wh"
    if u.startswith("°") or u.startswith("degree") or unit == "C":
        return "temp"
    if u in ("s", "sec", "secs", "second", "seconds"):
        return "sec"
    if u in ("min", "mins", "minute", "minutes"):
        return "minutes"
    if u in ("h", "hr", "hrs", "hour", "hours"):
        return "hours"
    if u in ("d", "day", "days"):
        return "days"
    if u in ("week", "weeks"):
        return "weeks"
    if unit == "A" or u.startswith("amp"):
        return "amps"
    if unit == "V" or u.startswith("volt"):
        return "volts"
    if u.startswith("fault"):
        return "faults"
    if u.startswith("ticket"):
        return "tickets"
    if u.startswith("rider"):
        return "riders"
    if u.startswith("trip"):
        return "trips"
    if u == "rs":
        return "rs"
    return None   # ordinals, "x", "times": any field


def _key_fits(family: str, key: str) -> bool:
    k = key.lower()
    return {
        "pct": lambda: "pct" in k,
        "km": lambda: "km" in k and "kmph" not in k and "whpkm" not in k,
        "kmph": lambda: "kmph" in k or "speed" in k,
        "whpkm": lambda: "whpkm" in k,
        "wh": lambda: "wh" in k,
        "temp": lambda: "temp" in k,
        "sec": lambda: k.endswith("_s"),
        "minutes": lambda: "minute" in k,
        "hours": lambda: "hour" in k,
        "days": lambda: "day" in k,
        "weeks": lambda: "week" in k,
        "amps": lambda: k.endswith("_a"),
        "volts": lambda: k.endswith("_v"),
        "faults": lambda: "fault" in k,
        "tickets": lambda: "ticket" in k,
        "riders": lambda: "rider" in k,
        "trips": lambda: "trip" in k,
        "rs": lambda: any(t in k for t in ("_rs", "amount", "rupee", "rent", "overdue")),
    }[family]()


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------
@dataclass
class Mention:
    text: str
    start: int
    kind: str                     # number | word | date | time | id
    value: str | None = None      # normalised: "31.4", "2026-09-27", "d2"
    unit: str | None = None
    status: str = "ungrounded"    # ok | ungrounded | unit_mismatch
    matched: str | None = None    # the input field that grounds it
    nearest: str | None = None    # for a failed number: closest input field


@dataclass
class Report:
    mentions: list[Mention] = field(default_factory=list)
    format_problems: list[str] = field(default_factory=list)

    @property
    def ungrounded(self) -> list[Mention]:
        return [m for m in self.mentions if m.status != "ok"]

    @property
    def grounded(self) -> bool:
        return not self.ungrounded

    @property
    def ok(self) -> bool:
        return self.grounded and not self.format_problems


# --------------------------------------------------------------------------
# input side
# --------------------------------------------------------------------------
def _leaves(obj, path: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


def _facts(inp: dict):
    numbers: list[tuple[str, Decimal]] = []
    strings: list[tuple[str, str]] = []
    for path, v in _leaves(inp):
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)):
            numbers.append((path, Decimal(str(v))))
        elif isinstance(v, str):
            strings.append((path, v))
    dates = set()
    for _, s in strings:
        try:
            dates.add(date.fromisoformat(s[:10]))
        except ValueError:
            pass
    return numbers, strings, dates


def _round(x: Decimal, dp: int) -> Decimal:
    return abs(x).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP)


# --------------------------------------------------------------------------
# note side
# --------------------------------------------------------------------------
def _blank(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def _resolve_date(kind: str, g: tuple, default_year: int) -> date | None:
    try:
        if kind == "ymd":
            return date(int(g[0]), int(g[1]), int(g[2]))
        if kind == "dmy":
            return date(int(g[2] or default_year), _MONTHS[g[1][:3].lower()], int(g[0]))
        return date(int(g[2] or default_year), _MONTHS[g[0][:3].lower()], int(g[1]))
    except (ValueError, KeyError):
        return None


def check(note: str, inp: dict) -> Report:
    """Every figure in `note`, and whether `inp` grounds it."""
    numbers, strings, dates = _facts(inp)
    default_year = min(dates).year if dates else date.today().year
    rep = Report()
    # "Rs1200" -> "Rs 1200", so the amount reads as a number, not an identifier.
    text = re.sub(r"(?i)\b(?:rs|inr)\.?(?=\d)", lambda m: m.group(0) + " ", note)

    for pat, kind in _DATE_PATTERNS:
        for m in pat.finditer(text):
            d = _resolve_date(kind, m.groups(), default_year)
            mt = Mention(m.group(0).rstrip("."), m.start(), "date", d.isoformat() if d else None)
            if d in dates:
                mt.status, mt.matched = "ok", "date"
            rep.mentions.append(mt)
            text = _blank(text, m.start(), m.end())

    for m in _TIME.finditer(text):
        mt = Mention(m.group(0), m.start(), "time", m.group(0).strip().lower())
        hit = next((p for p, s in strings if mt.value in s.lower()), None)
        if hit:
            mt.status, mt.matched = "ok", hit
        rep.mentions.append(mt)
        text = _blank(text, m.start(), m.end())

    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        if not (re.search(r"[A-Za-z]", tok) and re.search(r"\d", tok)):
            continue
        if _NUMBER_WITH_UNIT.match(tok):
            continue          # "38km", "3-day", "3rd": a number, handled below
        mt = Mention(tok, m.start(), "id", tok.lower())
        hit = next((p for p, s in strings if tok.lower() in s.lower()), None)
        if hit:
            mt.status, mt.matched = "ok", hit
        rep.mentions.append(mt)
        text = _blank(text, m.start(), m.end())

    for m in _NUMBER.finditer(text):
        raw = m.group(1)
        value = Decimal(raw.replace(",", ""))
        dp = len(raw.split(".")[1]) if "." in raw else 0
        um = _UNIT_AFTER.match(text[m.end():])
        unit = um.group("u") if um else None
        if unit is None and _CURRENCY_BEFORE.search(text[:m.start()]):
            unit = "rs"
        rep.mentions.append(_match_number(Mention(raw, m.start(), "number", str(value), unit),
                                          value, dp, numbers))

    for m in _WORD_NUMBER.finditer(text):
        if m.group("tens"):
            v = _TENS[m.group("tens").lower()] + (_WORDS[m.group("unit").lower()] if m.group("unit") else 0)
        elif m.group("small"):
            v = _WORDS[m.group("small").lower()]
        else:
            v = 100
        um = _UNIT_AFTER.match(text[m.end():])
        rep.mentions.append(_match_number(
            Mention(m.group(0), m.start(), "word", str(v), um.group("u") if um else None),
            Decimal(v), 0, numbers))

    rep.mentions.sort(key=lambda x: x.start)
    return rep


def _match_number(mt: Mention, value: Decimal, dp: int, numbers) -> Mention:
    family = _family(mt.unit)
    target = abs(value)
    fits = [(p, v) for p, v in numbers if family is None or _key_fits(family, p)]
    exact = next((p for p, v in fits if abs(v) == target), None)
    rounded = exact or next((p for p, v in fits if _round(v, dp) == target), None)
    if rounded:
        mt.status, mt.matched = "ok", rounded
        return mt
    elsewhere = next((p for p, v in numbers if _round(v, dp) == target), None)
    if elsewhere:
        mt.status, mt.matched = "unit_mismatch", elsewhere
        return mt
    if numbers:
        p, v = min(numbers, key=lambda pv: abs(abs(pv[1]) - target))
        mt.nearest = f"{p}={v}"
    return mt


# --------------------------------------------------------------------------
# format
# --------------------------------------------------------------------------
def check_format(note: str, inp: dict) -> list[str]:
    """The fixed three-line shape, and that STATUS/ACTION agree with the input."""
    lines = [ln.strip() for ln in note.strip().splitlines() if ln.strip()]
    labels = ("STATUS:", "WHY:", "ACTION:")
    if len(lines) != 3 or not all(ln.startswith(lb) for ln, lb in zip(lines, labels)):
        got = " / ".join(ln.split(":")[0][:12] for ln in lines)
        return [f"expected exactly STATUS / WHY / ACTION lines, got {len(lines)}: {got}"]
    status, why, action = (ln.split(":", 1)[1].strip() for ln in lines)
    problems = []
    if status != inp.get("status"):
        problems.append(f"STATUS is '{status}', input says '{inp.get('status')}'")
    n = len(why.split())
    if not WHY_MIN_WORDS <= n <= WHY_MAX_WORDS:
        problems.append(f"WHY is {n} words (band {WHY_MIN_WORDS}-{WHY_MAX_WORDS})")
    acts = parse_actions(action)
    if acts is None:
        problems.append(f"ACTION '{action}' is not one or two of: {', '.join(ACTIONS)}")
    elif status == "ok" and acts != ["none"]:
        problems.append(f"status ok but ACTION is '{action}'")
    elif status == "attention" and acts == ["none"]:
        problems.append("status attention but ACTION is 'none'")
    elif status == "no_data" and "check tracker" not in acts:
        problems.append(f"status no_data but ACTION is '{action}', expected 'check tracker'")
    elif "overuse" in (inp.get("reasons") or []) and "call rider" not in acts:
        problems.append(f"overuse: ACTION '{action}' must include 'call rider'")
    reasons = set(inp.get("reasons") or [])
    # Each bike action needs a signal behind it: a reason, or an open ticket of that kind.
    tickets = set(inp.get("open_ticket_types") or [])
    for a in acts or []:
        if a in ACTION_SUPPORT:
            codes, ticket = ACTION_SUPPORT[a]
            # a tyre ratio down 3%+ is a soft tyre in the making even before D2 flags it; a ratio UP is not
            dropped = a == "tyre check" and (inp.get("tyre_ratio_drop_pct") or 0) >= 3
            if not (codes & reasons or dropped or (ticket and ticket in tickets)
                    or (a == "check tracker" and status == "no_data")):
                problems.append(f"ACTION '{a}': nothing in the input points to it")
    # Ops, 2026-10-31: a service SERVICE_CALL_DAYS+ days overdue is raised with the rider. A
    # shorter delay may be mentioned only with an action for it (round 2: "service is 3 days
    # overdue" with ACTION none was "needs a fix"; "6 days overdue" with book service was sent).
    svc = inp.get("service_overdue_days") or 0
    if svc >= SERVICE_CALL_DAYS:
        if not re.search(rf"\b{svc}\s+days?\s+overdue\b|\boverdue\s+(?:by\s+)?{svc}\s+days?\b", why, re.I):
            problems.append(f"service {svc} days overdue; WHY must say so")
        if acts is not None and "call rider" not in acts:
            problems.append(f"service {svc} days overdue: ACTION must include 'call rider'")
    elif (re.search(r"\bservice\b(?:(?!\brent\b)[^.;:]){0,30}?\boverdue\b|\boverdue\b[^.;:]{0,12}?\bservice\b", why, re.I)
          and acts is not None and not {"book service", "call rider"} & set(acts)):
        problems.append(f"service {svc} days overdue is mentioned but nothing is done about it: "
                        f"under {SERVICE_CALL_DAYS} days, leave it out or book the service")
    # Ops, 2026-10-22: low km is chased only when the rent is not up to date.
    rent = inp.get("rent_overdue_days")
    if acts is not None and LOW_KM_REASONS & reasons and rent is not None:
        if rent > 0 and "call rider" not in acts:
            problems.append(f"low km and rent {rent} days overdue: ACTION must include 'call rider'")
        elif rent == 0 and reasons - NOTED_ONLY <= LOW_KM_REASONS and acts != ["none"]:
            problems.append(f"low km but rent is up to date and nothing else needs doing: ACTION is 'none', not '{action}'")
    # Ops, 2026-10-09: say when the rider went over the km allowance, and by how much
    # ("we will be cracking down on this"). Ops, 2026-10-22: only from OVERAGE_MENTION_KM
    # up; "6 over allotted doesn't matter", "4 over: no need to flag or mention".
    over = inp.get("km_over_allowance") or 0
    if over >= OVERAGE_MENTION_KM:
        said = {Decimal(m.value) for m in check(why, inp).mentions
                if m.kind in ("number", "word") and m.value is not None}
        if Decimal(str(over)) not in said:
            problems.append(f"rider was {over} km over the allowance; WHY must say so")
    elif over and re.search(r"\bover\s+(?:the\s+|its\s+)?(?:\d+\s*km\s+)?allowance|\ballotted\b", why, re.I):
        problems.append(f"only {over} km over the allowance: under {OVERAGE_MENTION_KM}, leave it out")
    # Ops, 2026-10-09: low km is always flagged, and the note must give the km.
    if ({"low_km_day", "low_km_streak", "low_km_streak_usual"} & set(inp.get("reasons") or [])
            and inp.get("km") is not None):
        said = {Decimal(m.value) for m in check(why, inp).mentions
                if m.kind in ("number", "word") and m.value is not None}
        if Decimal(str(inp["km"])) not in said:
            problems.append(f"low km day ({inp['km']} km); WHY must give today's km")
    return problems


# --------------------------------------------------------------------------
# claims
# --------------------------------------------------------------------------
# The number check proves a figure exists somewhere in the input; it cannot see
# a real figure attached to the wrong claim. The first baseline did exactly
# that: "5 km over allowance" (the 5 was the change since yesterday), "tyre
# ratio down 3.3%" (it rose 3.3%), "3 fault events" (3 was fault DAYS). These
# anchors pin the claims that matter to the one field that may back them, and
# check direction where the sentence states one.
_N = r"(\d+(?:\.\d+)?)"
_DOWN, _UP = ("down", "drop", "dropped", "fell", "lower", "below", "under", "less"), \
             ("up", "rose", "risen", "higher", "above", "over", "more")
CLAIMS = [
    # (pattern, field, sign group or None, what the claim is)
    (rf"{_N}\s*(?:km\s+)?over\s+(?:the\s+|its\s+)?(?:\d+\s*km\s+)?allowance", "km_over_allowance", None, "km over the allowance"),
    (rf"over\s+(?:the\s+)?allowance\s+by\s+{_N}", "km_over_allowance", None, "km over the allowance"),
    (rf"{_N}\s+(?:low-level\s+|new\s+)?fault\s+events?", "fault_events", None, "fault events today"),
    (rf"faults\s+on\s+{_N}\s+of", "fault_days_7d", None, "days with faults"),
    (rf"{_N}\s*km\s+today", "km", None, "today's km"),
    (rf"{_N}\s*(?:km\s+)?yesterday", "km_yesterday", None, "yesterday's km"),
    (rf"(?:7|seven)-day\s+average\s+(?:of\s+|is\s+)?(?:only\s+)?{_N}", "km_avg_7d", None, "the 7-day average"),
    (rf"(?:against|vs\.?|versus|with|below|above|under|over)\s+(?:a\s+|its\s+|the\s+|this\s+bike's\s+)?(?:normal\s+of\s+)?{_N}(?:\s*wh/km)?\s+(?:baseline|normal)",
     "whpkm_baseline", None, "the energy baseline"),
    (rf"(?:gps/rpm\s+|tyre\s+)?ratio\s+(?:is\s+|was\s+|has\s+)?(?:also\s+)?(down|dropped|fell|up|rose)\s+(?:by\s+)?{_N}\s*%",
     "tyre_ratio_drop_pct", "drop", "the tyre ratio change"),
    (rf"energy\s+(?:use\s+)?(?:is\s+|was\s+)?(up|down|higher|lower)\s+(?:by\s+)?{_N}\s*%", "whpkm_change_pct", "chg",
     "the energy change"),
    (rf"{_N}\s*%\s+(above|below|higher\s+than|lower\s+than|over|under)\s+(?:its\s+|the\s+|this\s+bike's\s+)?(?:baseline|normal)",
     "whpkm_change_pct", "chg", "the energy change"),
    (rf"{_N}\s*%\s+of\s+(?:moving\s+)?time\s+(?:above|over)\s+55", "over55_pct", None, "time over 55 km/h"),
    # "overdue" names two things since 2026-10-22: the service and the rent. Read the subject.
    # The span stops at the other subject: "rent up to date, service 8 days overdue" is no rent claim.
    (rf"service\b(?:(?!\brent\b)[^.;:]){{0,25}}?{_N}\s+days?\s+overdue", "service_overdue_days", None, "days the service is overdue"),
    (rf"rent\b(?:(?!\bservice\b)[^.;:]){{0,25}}?{_N}\s+days?\s+overdue", "rent_overdue_days", None, "days the rent is overdue"),
    (rf"{_N}\s+days?\s+since\s+(?:the\s+)?(?:last|service)", "days_since_service", None, "days since service"),
    (rf"{_N}\s+riders?\s+in\s+30\s+days", "riders_30d", None, "riders in 30 days"),
    (rf"{_N}(?:st|nd|rd|th)?\s+(?:low\s+)?days?\s+running", "low_km_days", None, "low days running"),
]
_CLAIMS = [(re.compile(p, re.I), f, s, what) for p, f, s, what in CLAIMS]


def check_claims(note: str, inp: dict) -> list[str]:
    """Key claims in WHY must cite the right field, in the right direction."""
    why = next((ln.split(":", 1)[1] for ln in note.splitlines() if ln.strip().startswith("WHY:")), note)
    problems = []
    for rx, field_, sign, what in _CLAIMS:
        for m in rx.finditer(why):
            groups = [g for g in m.groups() if g is not None]
            word = next((g.lower() for g in groups if not re.fullmatch(r"\d+(?:\.\d+)?", g)), None)
            raw = next(g for g in groups if re.fullmatch(r"\d+(?:\.\d+)?", g))
            said = Decimal(raw)
            dp = len(raw.split(".")[1]) if "." in raw else 0
            actual = inp.get(field_)
            if actual is None:
                problems.append(f'"{m.group(0).strip()}": {what} is not in the input')
                continue
            act = Decimal(str(actual))
            if _round(act, dp) != said:
                problems.append(f'"{m.group(0).strip()}": {what} is {actual}, not {raw}')
                continue
            if sign and word and act != 0:
                says_down = word.split()[0] in _DOWN
                # tyre_ratio_drop_pct is positive when the ratio FELL; the energy change is positive when it ROSE
                is_down = act > 0 if sign == "drop" else act < 0
                if says_down != is_down:
                    problems.append(f'"{m.group(0).strip()}": {what} went the other way ({actual})')
    if not inp.get("km_over_allowance"):
        for m in re.finditer(r"\bover\s+(?:the\s+|its\s+)?(?:\d+\s*km\s+)?allowance", why, re.I):
            # "0 over the allowance" / "not over the allowance" is true, just clumsy
            if not re.search(r"(?:\b0\s*(?:km\s*)?|\bnot\s+|\bno\s+(?:km\s+)?)$", why[:m.start()], re.I):
                problems.append("says over the allowance, but km_over_allowance is 0")
                break
    return list(dict.fromkeys(problems + check_reasoning(why, inp)))


# --------------------------------------------------------------------------
# reasoning: claims with no new number in them
# --------------------------------------------------------------------------
# Round 2 of the blind rating (2026-10-31): the models passed ~96% of the checks
# above, and ops would have sent under half of their notes. What the checks could
# not see: "88 km, in line with its average of 56", "32 km, above the average of
# 46", "6 fault events, the first in a week" (faults on 2 of the 7 days), "the new
# rider is the source", "tyre ratio is normal" (up 9.4%), "recover the bike".
_NEAR = ("near", "in line with", "close to", "around", "about", "back near", "back to", "level with")
_CMP = re.compile(r"\b(?:(far|well|way)\s+)?(near|in\s+line\s+with|close\s+to|around|about|back\s+near|back\s+to|"
                  r"level\s+with|above|over|under|below|more\s+than|less\s+than)\s+(?:this\s+rider's\s+|this\s+bike's\s+|its\s+|"
                  r"the\s+|their\s+)?(?:usual\s+|normal\s+)?(?:7-day\s+|seven-day\s+)?average(?:\s+of\s+(\d+(?:\.\d+)?))?", re.I)
_FIRST = re.compile(r"\bfirst\b[^.;:]{0,25}?\bin\s+(?:a|the\s+last|the\s+past|7|seven)\s+(?:week|days)\b", re.I)
_NO_FAULTS = re.compile(r"\bno\s+(?:fault\s+events?|faults?)\s+(?:in|for|over)\s+(?:a|the\s+last|the\s+past|the\s+previous)\s+"
                        r"(?:week|7\s+days)\b", re.I)
_UNSUPPORTED = [
    (r"\brecover(?:s|ed)?\s+(?:the\s+bike|it)\b|\brepossess", "'recover the bike' is not an action ops takes from a note"),
    (r"\b(?:may\s+be|is|effectively)\s+lost\b", "calls the bike lost; nothing in the input shows that"),
    (r"\bis\s+the\s+source\b|\bpast\s+due\b", "names a cause the input does not show"),
    (r"\bmention\s+it\b|\bflag\s+the\s+low\s+distance\b", "talks to the writer ('mention it'), not to ops"),
    (r"\bthe\s+most\b|\brecord\b|\bhighest\b|\blowest\b|\bever\b", "a superlative: the input holds 7 days of history, not more"),
]
_HOLDS_BACK = re.compile(r"\b(?:holding|holds|held)\s+(?:the\s+|this\s+)?riders?\s+back\b|\bslowing\s+(?:the\s+)?rider\b|"
                         r"\bholding\s+(?:them|riders)\s+back\b", re.I)
_TYRE_FINE = re.compile(r"\btyre\s+(?:ratio\s+)?(?:is\s+|looks\s+|reads\s+)?(?:normal|fine|ok|okay)\b", re.I)


def check_reasoning(why: str, inp: dict) -> list[str]:
    problems = []
    km, avg = inp.get("km"), inp.get("km_avg_7d")
    for m in _CMP.finditer(why):
        strong, word, n = (m.group(1) or "").lower(), " ".join(m.group(2).lower().split()), m.group(3)
        if n is not None and avg is not None and Decimal(n) != Decimal(str(avg)):
            continue    # a number that is not the average: the claims check above reports it
        cat = km_vs_avg(km, avg)
        if cat is None:
            problems.append(f'"{m.group(0)}": compares with the 7-day average, which is not in the input')
            continue
        if word in _NEAR:
            ok = cat == "near"
        elif word in ("above", "over", "more than"):
            ok = km > avg and (not strong or cat == "well above")
        else:
            ok = km < avg and (not strong or cat == "well below")
        if not ok:
            problems.append(f'"{m.group(0)}": today\'s {km} km is {cat} the 7-day average of {avg}')
    fd = inp.get("fault_days_7d")
    if _FIRST.search(why) and not (fd == 0 and (inp.get("fault_events") or 0) > 0):
        problems.append(f'"{_FIRST.search(why).group(0)}": faults were on {fd} of the previous 7 days')
    if _NO_FAULTS.search(why) and fd:
        problems.append(f'"{_NO_FAULTS.search(why).group(0)}": faults were on {fd} of the previous 7 days')
    for rx, what in _UNSUPPORTED:
        m = re.search(rx, why, re.I)
        if m:
            problems.append(f'"{m.group(0)}": {what}')
    if _HOLDS_BACK.search(why) and not LOW_KM_REASONS & set(inp.get("reasons") or []):
        problems.append(f'"{_HOLDS_BACK.search(why).group(0)}": explains low km on a day that is not a low-km day')
    t = inp.get("tyre_ratio_drop_pct")
    if _TYRE_FINE.search(why) and (t is None or abs(t) >= 5 or {"tyre_pressure", "tyre_pressure_watch"}
                                   & set(inp.get("reasons") or [])):
        problems.append(f'"{_TYRE_FINE.search(why).group(0)}": the tyre ratio is '
                        + ("not in the input" if t is None else f"{'down' if t > 0 else 'up'} {abs(t)}%"))
    return problems


def check_pair(note: str, inp: dict) -> Report:
    rep = check(note, inp)
    rep.format_problems = check_format(note, inp) + check_claims(note, inp)
    return rep


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _describe(m: Mention) -> str:
    where = {"unit_mismatch": f"unit '{m.unit}' does not fit; value only in {m.matched}",
             "ungrounded": f"nearest {m.nearest}" if m.nearest else "not in input"}[m.status]
    return f'  {m.status:<13} {m.kind:<6} "{m.text}"  ({where})'


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pairs", nargs="?", help='JSONL, one {"id","input","note"} per line')
    ap.add_argument("--input", help="a single input JSON file")
    ap.add_argument("--note", help="a single note text file")
    ap.add_argument("--json", action="store_true", help="print results as JSON")
    a = ap.parse_args(argv)

    if a.pairs:
        pairs = [json.loads(ln) for ln in Path(a.pairs).read_text(encoding="utf-8").splitlines()
                 if ln.strip()]
    elif a.input and a.note:
        pairs = [{"id": Path(a.note).stem,
                  "input": json.loads(Path(a.input).read_text(encoding="utf-8")),
                  "note": Path(a.note).read_text(encoding="utf-8")}]
    else:
        ap.error("give a pairs file, or --input and --note")

    results = [(p.get("id", str(i)), check_pair(p["note"], p["input"])) for i, p in enumerate(pairs)]

    if a.json:
        print(json.dumps([{"id": pid, "grounded": r.grounded, "format_problems": r.format_problems,
                           "mentions": [asdict(m) for m in r.mentions]} for pid, r in results],
                         ensure_ascii=False, indent=1))
    else:
        n_notes = len(results)
        n_grounded = sum(r.grounded for _, r in results)
        n_nums = sum(len(r.mentions) for _, r in results)
        n_bad = sum(len(r.ungrounded) for _, r in results)
        n_fmt = sum(bool(r.format_problems) for _, r in results)
        pct = lambda a_, b_: f"{100 * a_ / b_:.1f}%" if b_ else "-"
        print(f"{n_notes} notes | {n_grounded} fully grounded ({pct(n_grounded, n_notes)}) | "
              f"{n_nums} figures, {n_bad} ungrounded ({pct(n_bad, n_nums)}) | "
              f"{n_fmt} with format problems")
        for pid, r in results:
            if r.ok:
                continue
            print(f"FAIL {pid}")
            for m in r.ungrounded:
                print(_describe(m))
            for p in r.format_problems:
                print(f"  format        {p}")
    return 0 if all(r.ok for _, r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
