# Input and output format — DRAFT for ops sign-off

Week 1 of the brief ends with "schema + 20 sample pairs agreed with ops". This
is the schema half. Everything marked **draft** is a proposal, not a decision.

One training pair = **one bike on one day**: the input below, and a three-line
note an ops person would be happy to read at 20:00.

## The input: one bike-day

Built by `nano/features.py` from `sql/export_bike_days.sql`. Every value is
computed in code from data dated on or before that day. The note may quote any
number here and nothing else.

| Field | Meaning |
|---|---|
| `bike`, `date` | fleet code, IST day |
| `status` | `attention` / `watch` / `ok` / `no_data`, decided in code (below) |
| `reasons` | reason codes behind the status (below) |
| `status_yesterday`, `new_reasons` | what changed since yesterday |
| `data` | `ok`, `partial` (distance or CAN missing), `missing` (nothing at all) |
| `on_rent`, `rider_tenure_days`, `rider_changed`, `riders_30d` | who has the bike, since when, how many riders in 30 days |
| `km`, `km_yesterday`, `km_change`, `km_avg_7d` | distance (odometer feed, same figure as the daily report) |
| `low_km_days` | consecutive days under 100 km ending today, inside the current rental |
| `km_over_allowance` | km above the 140 km/day allowance |
| `active_minutes` | minutes with ignition on |
| `whpkm`, `whpkm_baseline`, `whpkm_change_pct` | today's energy use, the bike's own 30-day median before today, and the change |
| `avg_current_a` | mean discharge current while moving |
| `tyre_ratio_drop_pct` | GPS-speed / motor-RPM ratio below its 30-day median (tyre pressure) |
| `over55_pct`, `longest_over60_s` | share of moving time above 55 km/h; longest run above 60 km/h |
| `max_motor_temp_c`, `max_controller_temp_c` | daily peaks |
| `fault_events`, `fault_days_7d` | CAN samples with a fault bit today; days with faults in the previous 7 |
| `days_since_service`, `service_overdue_days` | last periodic/inspection service; days past the 14-day interval |
| `open_tickets`, `open_ticket_types` | tickets open at the end of the day |
| `limits` | the thresholds above, so a note can say "under 100 km" and stay grounded |

## Reason codes and status

Status is the worst severity among the reasons. `info` reasons are listed so
a note can mention them but never raise the status. `no_data` when the only
status-raising reason is `missing_data`. The model never decides status; it
explains it.

| Code | Severity | Fires when |
|---|---|---|
| `missing_data` | attention | on rent, and no distance, GPS or CAN at all |
| `overspeed` | attention | D1 flag today: > 5% of moving time above 55, or a 90 s run above 60 |
| `tyre_pressure` | attention | D2 flag from the GPS/RPM ratio drop |
| `rolling_load` | attention | D2 flag from the energy residual CUSUM |
| `habitual_overload` | attention | D3 flag: residual above 2σ on 3 of the last 5 days |
| `low_km_streak` | attention | under 100 km on each of the last 3 days, rider held the bike 3+ days, and either a drop from the rider's normal or a bike signal |
| `new_faults` | attention | fault events today and none on the previous 7 days |
| `fault_spike` | attention | 20 or more fault events today (about the top 5% of fault days) |
| `urgent_ticket` | attention | an open ticket at high or critical priority |
| `tyre_pressure_watch` | watch | the GPS/RPM ratio half of D2 says watch (drifting down) |
| `rolling_load_watch` | watch | the energy half of D2 says watch (drifting up); split from the above on 2026-10-09 |
| `overload_watch` | watch | D3 says watch |
| `distance_drop` | watch | today under half the 7-day average (average at least 60 km) |
| `low_km_day` | watch | under 70 km today; not on the handover day (ops decision, below) |
| `low_km_streak_usual` | watch | 3+ days under 100 km, the rider's 7-day average is also under 100, nothing on the bike |
| `open_ticket` | watch | any other open ticket |
| `service_overdue` | watch | more than 14 days past the service due date |
| `partial_data` | watch | distance or CAN missing for the day |
| `new_rider` | watch | rider took the bike today or yesterday |
| `overspeed_watch` | info | D1 watch: some time above 55, under the flag threshold |
| `over_allowance` | info | today above 140 km |
| `faults` | info | fault events today (under 20), and on earlier days too |

D1/D2/D3 are `energy_fleet_status()` ported line for line (`tests/test_parity.py`
runs both). One deliberate difference: D1 counts only when the bike has
overspeed data for *that* day; the ops report reuses the last row it has,
which would have the note describe stale riding as today's.

**Draft decisions for ops:** the severities in this table (the three `info`
rows were demoted on 2026-09-29, see below), the fault-spike threshold of 20,
and whether an overdue service should be `attention` rather than `watch`.

## Ops decisions (Adit, 2026-10-09, while reviewing the seed notes)

* **Over the allowance is always mentioned**, with the km over: "we will be
  cracking down on this". It does not raise the status on its own, but the
  note flags it for the rider and never calls it a normal day. The km is
  enforced by `check_format`; the wording is in the seed examples.
* **Low km is flagged**, because "a rider who is not riding has no way to pay
  the rent". The note must give the day's km (enforced by `check_format`).
  * One day under **70 km** (not 100) is a minor flag: `low_km_day`, watch.
    The handover day is exempt.
  * 3+ days under 100 km is a minor flag when it is the rider's usual level
    (7-day average under 100), today is at least half that average, and
    nothing on the bike could explain it: `low_km_streak_usual`, watch. "If
    it's sticking with the average it's probably okay." (Rule A, chosen
    2026-10-09: 13 km against a usual 60 is a drop, not "sticking".)
  * It needs `attention` (`low_km_streak`) when it is a drop from the rider's
    normal, or when the bike may be the cause (tyre, faults, a ticket).
* **Over the limit and overspeeding together**: raise it as a concern and call
  the rider.
* **Low km with a bike problem**: the action is the bike (e.g. tyre check), not
  "call rider", but it still needs ops attention.
* Effect on the real fleet: ok 350, watch 322, attention 198.
* A tyre-ratio drop the detector did not flag (a noisy bike) may still be
  mentioned when it is large, as context for the action.

## Ops decisions (Adit, 2026-10-22, from the blind rating)

The blind rating (`tools/rating.py`, 30 held-out bike-days) found that every
note marked "needs a fix" or "wrong" broke a rule, not a fact: on one day all
three writers were wrong together. These replace the 2026-10-09 rules where
they conflict.

* **Overage is mentioned only from 20 km over** (`over_allowance`, info).
  Under 20 the note leaves it out: "6 over allotted doesn't matter", "4 over:
  no need to flag or mention". Enforced both ways by `check_format`.
* **Heavy overuse needs a call** (`overuse`, watch): 80+ km over today, or a
  7-day average of 200+ km ("7 day avg is absurd, call rider"). The action must
  include `call rider`.
* **Overspeed needs action only at 10% of moving time over 55 km/h, or one run
  over 60 km/h of 3 minutes** (`overspeed`, attention). The D1 detector still
  flags at 5% / 90 s, to match prod's `energy_fleet_status()`; between the two
  it is `overspeed_watch`, noted only. Rated: 6.2% and a 90 s run "no action
  needed"; 12.7% and 210 s sent as is.
* **Up to two actions**, comma-separated, e.g. `tyre check, call rider`.
  "none" stays on its own. (Five comments asked for two.)
* **No low-km flags in a rider's first 3 days** (`low_km_day`, `distance_drop`):
  "no action if first few days are very low, riders get used to it first".
  3 days is our reading of "first few days".
* Effect on the 870 bike-days of the 2026-09-29 export: ok 328, watch 398,
  attention 144; overspeed attention 104 -> 21 days; overuse on 158 days (18%).
* Open: rent. "If rent is up to date and sticking with the average, no need to
  call rider." The input has no rent status yet; `payment_schedule` (due date,
  paid, linked payment) can rebuild it per day, approximately, because a
  postponed due keeps only its latest due date. (Done 2026-10-22: rent up to
  date + only low km -> ACTION none; round 2 upheld it, 6 of 6 sent.)

## Ops decisions (Adit, 2026-10-31, from round 2 of the blind rating)

Round 2 (one ops rater, all 30 days, every note judged): send as is / wrong was
teacher 93% / 0%, 3B 43% / 37%, 1.5B 33% / 27%, while the models passed ~96%
of the checks. What the checks missed were claims with no new number in them.

* **A service 7+ days overdue is raised with the rider** (`service_late`,
  watch; `service_overdue` stays at 15+): the note says how many days and the
  action includes `call rider`. Under 7 days it is left out, or mentioned only
  with an action for it ("3 days overdue" with ACTION none was "needs a fix",
  "6 days overdue" with book service was sent).
* **Overage 20-79 km on an otherwise ok day: ACTION stays `none`** (all three
  writers were "needs a fix" there; Adit kept the rule).
* New checks (`grounding.check_reasoning`, `check_format`), validated on the
  90 rated notes: they fail all 19 marked wrong and 3 of the 51 sent (two
  because of the new service rule, one "near" at 15.2%).
  * Comparison words against the 7-day average must be true: "near / in line
    with" within 15%, "above"/"below" the right way, "well / far" 25%+.
  * "First in a week" needs no faults on the previous 7 days.
  * No "recover the bike", "lost", "is the source", "mention it", "the most".
  * "Holding the rider back" only explains a low-km day; "tyre is normal" only
    with no tyre reason and the ratio within 5%.
  * Each bike action needs its signal: tyre check a tyre reason or the ratio
    down 3%+, brake check an energy/load reason, electrical check faults,
    battery check a battery ticket, check tracker missing/partial data.
* Prompt v4 (`nano.prompt.view_v4`) gives the model those facts in words:
  `km_vs_7day_avg` (well above / above / near / below / well below),
  `service` ("11 days since the last, not overdue"), `fault_history`.

## Measured on the real fleet (export of 2026-09-29)

870 on-rent bike-days, 27 bikes, 2026-08-11 .. 2026-09-28. Under the draft
table above: **watch 556, attention 247, ok 67**. A status that is "watch" on
64% of days tells ops nothing. Three reasons fire on ordinary days:

| Reason | Fires on | Why it is ordinary here |
|---|---|---|
| `over_allowance` | 48% of days | median day is 137 km, 75th percentile 185 km: going over 140 is how this fleet works. It is a billing matter (overage), not the bike |
| `overspeed_watch` | 59% of days have some time above 55 | median share when non-zero is 1.2%; the D1 *flag* (> 5%, or 90 s above 60) is the real signal |
| `faults` (recurring) | 23 of 27 bikes | median 2 fault samples on a day with any; background noise, except `new_faults` and spikes (max seen: 169) |

**Applied 2026-09-29:** those three are now `info`: still in the input as
facts and reasons, no longer raising the status. Spikes of 20+ fault events
became their own `attention` reason (10 days on 6 bikes). Result: **ok 368,
watch 249, attention 253**. On 2026-09-28, 16 of 26 bikes need a look (10
attention) instead of 24. For ops to confirm.

Also measured:
* `partial_data` (143 days) is always "distance present, no CAN".
* 35 of the 108 `low_km_streak` days fall on days with missing or partial data,
  and 33 have 0 or no km: about a third of low-km flags are tracker gaps, not
  idle riders. The note must say which (the input's `data` field carries it).

## The note: three lines

```
STATUS: attention
WHY: GPS/RPM ratio down 5.0% against its 30-day median with the same rider and normal energy use: likely low tyre pressure.
ACTION: tyre check
```

* `STATUS` is copied from the input.
* `WHY` is 6–45 words. Every figure comes from the input; no bike id or date
  needed (the row already carries them). Plain words, no detector names (D1/D2).
* `ACTION` is exactly one of the list below. `ok` → `none`; `attention` → not
  `none`; `no_data` → `check tracker`.

**Draft action list:** `none`, `tyre check`, `brake check`, `battery check`,
`electrical check`, `call rider`, `check tracker`, `book service`.

## What `nano/grounding.py` enforces

* Every number, number word, date, clock time and letters-plus-digits
  identifier in the note must be in the input. Rounding is allowed (31.43 →
  "31.4" or "31"), approximation is not ("30"). A unit narrows the match:
  "2.4 km" must be a km field.
* The three-line shape, the status, the action list and the status/action rules,
  plus the ops rules: km over the allowance and low km must be stated.
* **Claims** (added 2026-10-09 after the first baseline run): a number can
  exist in the input and still be attached to the wrong claim. The untuned
  model wrote "139 km, 5 km over allowance" (the 5 was the change since
  yesterday), "tyre ratio down 3.3%" (it rose 3.3%) and "3 fault events" (3
  was the number of fault *days*). `check_claims` pins about 16 common
  phrasings to the one field that may back them ("N over the allowance" →
  `km_over_allowance`, "N fault events" → `fault_events`, "ratio down N%" →
  `tyre_ratio_drop_pct` with the sign checked, ...) and flags "over the
  allowance" when nobody was over.
* Still not checked automatically (as of 2026-10-09): phrasings outside those
  patterns, vague comparisons ("in line with"), and whether the reasoning is
  sound. That is what the blind ops rating is for. Round 2 of the rating then
  showed which of those matter, and `check_reasoning` has covered them since
  2026-10-31 (see "Ops decisions 2026-10-31" above).

## Left out of v1, on purpose

* **Rent overdue.** The daily report shows it, but it is about the rider's
  account, not the bike, and past overdue state is hard to rebuild: the rent
  engine keeps one open due per rider and was rewritten on 2026-09-20. It can
  be added later if ops wants it in the note.
* **State of charge.** Only the latest value is stored, and it is fresh on 5 of
  26 bikes (Intellicar gap; KRIDN would close it).
* **Rider score.** Weekly, not daily, and the scoring job has not run since
  2026-09-02 (a stalled scheduled job).
* **Battery voltage.** In the telemetry, but there is no agreed threshold, so
  the model would be free to comment on it arbitrarily.
