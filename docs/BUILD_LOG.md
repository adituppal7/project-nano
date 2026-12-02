# Project Nano — Phase 1: fleet report SLM

A small open model (Qwen2.5 1.5B + LoRA) that writes the daily ops note for
each bike from that bike's day of data, self-hosted, with every figure in the
note traceable to its input. The plan is in
[docs/Project_Nano_SLM_Brief.pdf](docs/Project_Nano_SLM_Brief.pdf); the input
and note format ops has to agree is in [docs/FORMAT.md](docs/FORMAT.md).

The live daily report is template-rendered (an HTML table, no LLM), so the
corpus comes from distillation: a frontier model drafts notes, ops corrects
them, the small model trains on the corrected pairs.

## Status

- [x] Bike-day export query (`sql/export_bike_days.sql`)
- [x] Point-in-time input builder, including a line-for-line port of
      `energy_fleet_status()` (`nano/features.py`)
- [x] Grounding + format check (`nano/grounding.py`)
- [x] Tests: 51, including the real SQL run in PGlite against a synthetic fleet
- [x] Export run against production (2026-09-29): 1,094 rows, 27 bikes; 870
      on-rent bike-days from 2026-08-11. The port matches prod's live
      `energy_fleet_status()` on all 25 bikes, all 16 fields; prod's function
      body is identical to patch_121
- [x] Recalibrated on real data: three reasons that fire on ordinary days are
      now `info` (listed, never raise the status); status split ok 368 /
      watch 249 / attention 253 (FORMAT.md, "Measured")
- [x] 20 draft seed pairs (`data/seed_pairs_draft.jsonl`): real bike-days from
      20 Aug to 16 Sep, none from the held-out last 10 days, covering every
      status and the common and rare reason mixes; all pass the check
- [x] Seed review done (Adit, 2026-10-09, in chat): 17 OK, 3 edited, all
      grounded -> `data/seed_pairs.jsonl` (5 ok / 7 watch / 8 attention, 15
      bikes). The review changed the rules: see FORMAT.md, "Ops decisions"
- [ ] Remaining FORMAT.md questions: overspeed flag level, fault-spike 20,
      service overdue severity, action list
- [x] Baseline, untuned Qwen2.5-1.5B-Instruct Q4_K_M + 20 seed examples, 256
      held-out bike-days (2026-10-09): **not good enough, so fine-tuning is justified**.
      62% of notes pass every check (attention days 47%); 96% have no invented
      number, but 34% state something false with a real number (wrong field,
      reversed direction); overspeed mentioned on 1 of 37 overspeed days.
      1.8 s per note on the laptop GPU. Details: data/baseline/*/report.md
- [x] Same baseline with Qwen2.5-3B (2026-10-09): better, still not enough.
      74% pass every check (attention 72%); false claims in 45 of 256 notes
      (18%, vs 34% for 1.5B); overspeed mentioned on 26 of 37 days (vs 1);
      2.8 s per note. Training goes ahead (it is also the point of the project)
- [x] Corpus (2026-10-09), drafted in-session by Claude as the teacher, every
      note through the full check: train 527 (507 + 20 seeds; ok 226 / watch 192 /
      attention 109), validation 87 (15-18 Sep). `tools/corpus.py`
- [x] Local training stack: `tools/setup_train_env.sh` (torch 2.14 cu126,
      transformers 5.19, peft 0.21, bitsandbytes 0.50; regex pinned to
      2025.10.22 because Windows Smart App Control blocks the newest build)
- [x] First LoRA run `r16` on the laptop GPU (2026-10-09): rank 16, alpha 32,
      lr 2e-4, 3 epochs, 99 steps, 44.5 min, peak 3.3 GB. 18.5M trainable weights
      beside 1.54B frozen. Validation loss 2.274 -> 0.425 (best at step 70, then
      the first sign of overfitting). Held-out 256: **87.9% pass every check**
      (untuned 1.5B 64.8%, untuned 3B 75.8%), attention days 78% (52% / 70%),
      false-claim notes 11 (79 / 41), overspeed mentioned 34/37 (2 / 22),
      1.35 s per note. Regressions: overage omitted on 11 of 117 days; signs of
      negative changes still misread; missing-CAN days under-mentioned
- [x] One-knob experiments against r16 (2026-10-10, `runs/<name>`; table from
      `tools/compare_runs.py`). Pass every check / false-claim notes:
      `seed1` (only the seed changed) 90.6% / 10, so a single run moves ~3
      points by luck; `e2` 2 epochs 84.8% / 10 (worse: the shorter schedule
      cools the lr early, val 0.504); `up2` attention x2 92.6% / 13 (attention
      days 74/82, best so far); `r8` rank 8 89.8% / 8 (half the weights, same
      notes: capacity is not the limit); `v2` prompt v2 89.5% / **2** (direction
      and wrong-field claims gone: the data fix, which no training knob touched)
- [x] Combined recipe, prompt v2 + attention x2, on two seeds (`v2up2`,
      `v2up2-seed1`): pass 90.6 / 91.8% (r16 recipe on two seeds: 87.9 / 90.6%),
      false-claim notes 7 / 3 (11 / 10), direction errors 0 in every v2 run,
      ok days 93 / 98 of 98. New weak spot: notes with an invented number 8 / 12
      (r16 5), half of them a made-up tyre "threshold" ("below its 0.5
      threshold"): the model borrows "past the 90 s flag" phrasing for tyres,
      which have no fixed limit. The number check catches every one.
      **Recipe for the 3B: prompt v2, rank 16, alpha 32, lr 2e-4, 3 epochs,
      attention x2.**
- [x] No invented numbers (`nano/guard.py`). **The ship gate** is the hard
      block: a note that fails any check is replaced by a template note built
      from the input (passes every check on all 870 real bike-days), so no
      figure that is not in the input can reach ops. On v2up2-seed1 it replaces
      21 of 256 notes (8%). Also tried: **constrained decoding**
      (`tools/numguard.py`, `eval --guard`): Qwen writes each digit as its own
      token, so only digits leading to an input number are allowed. Invented
      figures 12 -> 5 and pass 91.8 -> 94.1%, but it is a trap: none of the 9
      notes it changed became right, and 5 now pass while false ("below its
      0.0 threshold", "18-day average of 140"). It hides the error from the
      check instead of removing it. Not used for shipping
- [x] Final model, Qwen2.5-3B + LoRA on Colab (`tools/colab_3b.ipynb`, data from
      `tools/make_colab_bundle.py`), run `3b-v2up2` 2026-10-10: Tesla T4, fp16 with
      loss scaling, 120 steps, 52 min, peak 5.0 GB, 29.9M trainable weights. Val
      loss 2.689 -> 0.400 (best at step 80, then overfitting as on the 1.5B).
      Held-out 256: **93.8% pass every check** (same recipe on the 1.5B: 90.6 /
      91.8%; untuned 3B 75.8%), attention days 72/82, false-claim notes 3,
      direction errors 0, **covers every reason 96.9%** (1.5B ~88%; missing-CAN
      days not mentioned 2 vs 14), invented figures 7 and no made-up tyre
      thresholds, ship gate replaces 16 of 256 (6%). Second seed
      `3b-v2up2-seed1` (2026-10-11): val 0.390, **96.5% pass**, attention 75/82,
      coverage 95.3%, gate replaces 9. Both 3B seeds beat both 1.5B seeds
      (93.8 / 96.5 vs 90.6 / 91.8): the gap is the model, not luck. **Ship
      `3b-v2up2-seed1`**, chosen by validation loss (0.390 vs 0.400), not by the
      held-out score, so 96.5% stays an honest estimate
- [ ] Serving (2026-10-11, in progress): llama.cpp (llama-cpp-python 0.3.4) with
      GGUF files from llama.cpp v0.6.0's converters (C:/dev/llama-convert).
      Adapter as GGUF (`convert_lora_to_gguf.py`) on the Q4_K_M base: 3B seed1
      88.3% raw: it dropped the `WHY:` label in 20 notes (base rounded by Q4_K_M,
      adapter trained against bitsandbytes NF4); `nano.prompt.clean` now puts
      missing labels back (words untouched) -> 94.9%, and the gate cleans first.
      Surprise: the 1.5B seed1 served the same way scores 98.0% (merged then
      Q4_K_M: 97.3%) vs 91.8% measured in the training stack: evaluate what you
      ship. Merge path: `tools/merge_lora.py` (W + alpha/r * B@A; the fine-tune
      moved each matrix 0.4-1.0%), `convert_hf_to_gguf.py`, `tools/quantize_gguf.py`
- [x] Serving decision (2026-10-11), all on the laptop GPU, 256 held-out days.
      "Pass" = every check after label repair; "complete" = pass AND mentions
      every status-raising reason:

      | served as | size | pass | complete | s/note |
      |---|---|---|---|---|
      | 1.5B seed0 / seed1, Q4_K_M base + adapter | 1.0 GB | 96.9 / 98.0 | 88.3 / 89.1 | 1.0 |
      | 1.5B seed1 merged Q4_K_M | 0.99 GB | 97.3 | 89.5 | 0.83 |
      | 3B seed1 merged Q4_K_M | 1.93 GB | 95.3 | 89.8 | 1.36 |
      | **3B seed1 merged Q5_K_M** | **2.22 GB** | **96.1** | **93.4** | **1.44** |
      | 3B seed1 merged Q8_0 | 3.29 GB | 95.7 | 91.0 | 1.73 |

      The 1.5B fails fewer checks but more often leaves a reason out (missing
      CAN data, tyre on watch), and a left-out reason is silent: the gate cannot
      see it. The 3B at 4 bits drops labels and coverage; at 5 bits it is back
      to its Colab level; 8 bits adds nothing. **Ship the merged 3B Q5_K_M**
      (`C:/dev/models/nano-3b-v2up2-seed1-merged-q5_k_m.gguf`) behind the gate.
      Superseded 2026-10-23 (below); the merged files were cleared, and
      `tools/merge_lora.py` rebuilds any of them from runs/*/adapter_best
- [ ] Blind ops rating from the brief: SET UP 2026-10-13, waiting for raters.
      `tools/rating.py` drew 30 held-out bike-days (12 attention / 10 watch / 8
      ok, seed 20261013, at most 2 per bike); each gets three notes in a random
      A/B/C order: the 3B Q5_K_M as shipped (through the gate), the 1.5B as
      served (through the gate), and a teacher note written from the facts only
      (30/30 pass every check). The page (a private rating page built
      from `tools/rating_page.html`) shows no bike ID or rider
      key; which note is which lives only in data/rating/key.json. Each rater's
      answers are one document `ratings/<their id>`, readable only by the owner.
      Export the answers, then `python tools/rating.py analyze FILE`
- [x] Blind rating result (2026-10-22, one rater): too few verdicts per source to
      rank the models, but every "needs a fix" / "wrong" was a rule problem, not a
      writing one. New ops rules (docs/FORMAT.md, "Ops decisions 2026-10-22"):
      overage only from 20 km, overuse (80+ over or 7-day average 200+) -> call,
      overspeed at 10% / 3 min, up to two actions, rent decides the low-km call,
      no low-km flags in a rider's first 3 days. Prompt v3 carries them
- [x] Re-export 2026-10-22 (read-only): 1,715 rows to 2026-10-21, now with rent
      status per day (`rent_overdue_days`, from payment_schedule; approximate for
      postponed dues). Splits moved (nano/splits.py): train to 10-07, val
      10-08..11, test 10-12..21. Corpus redone under the new rules: train 1,097
      (433 ok / 531 watch / 133 attention, 116 with two actions), val 81, every
      note through the full check; 13 seeds kept as reviewed, 7 redrafted
- [x] Retrain on the new corpus (2026-10-23), served in llama.cpp on the 219
      test days 12-21 Oct (runs/compare_2026-10-23.md):

      | served as                                  | pass  | complete | false claims | gate | s/note |
      |--------------------------------------------|------:|---------:|-------------:|-----:|-------:|
      | 1.5B `v3up2`, Q4_K_M base + LoRA           | 95.9% | 90.9%    | 0            | 9    | 0.96   |
      | 3B `3b-v3up2`, Q4_K_M base + LoRA          | 97.3% | 93.6%    | 3            | 6    | 1.52   |
      | 3B merged, Q5_K_M                          | 94.5% | 89.5%    | 3            | 12   | 1.25   |
      | 3B merged, Q4_K_M                          | 0%    | -        | -            | 219  | 1.05   |

      The merged Q4_K_M writes "status:" / "action:" in lower case (80% even with
      the labels fixed). Why merging hurts: the fine-tune moves each matrix by
      0.4-0.9% (norm), Q5_K rounding moves it ~3.7% and Q4_K ~7.3%, so merging
      and then quantising rounds the fine-tune itself; base + LoRA keeps the
      adapter at f16. This reverses the 2026-10-11 pick. The 3B's false claims
      are all "serviced N days ago" written as "service N days overdue" (the
      corpus never does that; the 1.5B never does it). Both models break "rent
      paid + only low km -> none" (1.5B 7x, 3B 1x) although all 116 such training
      notes say none: open question to ops. **Ship candidate: 3B Q4_K_M base +
      `nano-3b-v3up2-lora-f16.gguf` behind the gate.** One seed each (~3 points
      of seed noise)
- [ ] Blind rating round 2 (2026-10-23): `rating.py` now has rounds (r1 files
      moved to data/rating/r1/). r2 = 30 test days (4 drawn from "rent paid,
      only low km", then 10 attention / 10 watch / 6 ok; 6 rule days in all),
      ship = 3B base + LoRA, small = 1.5B, teacher notes 30/30 pass and cover
      every reason. The page now locks Next until all three notes have a
      verdict and one is picked. Private rating page, same access rules as r1
- [x] Round 2 result (2026-10-31, one rater, all 30 days, every note judged;
      data/rating/r2/export-2026-10-31): send as is / wrong: **teacher 93% / 0%,
      3B 43% / 37%, 1.5B 33% / 27%**; picked best: teacher 26, 3B 3, 1.5B 1.
      The models pass ~96% of the checks yet ops would send under half: the
      checks are blind to claims without a new number. Biggest kind: comparison
      words vs the 7-day average ("near", "in line with", "above"). Audit on the
      219 test days: 1.5B wrong in 42 of 75 such comparisons (33 "above" when
      below), 3B 13 of 79; the corpus itself has 11 of 167 loose ones ("in line
      with 52" at 69 km). Others: made-up causes ("the new rider is the source",
      "tyre ratio is normal" at up 9.4%, "recover the bike"), "first in a week"
      when faults were on 2 of 7 days. All 3 gate fallback notes rated "send".
      The rent-paid low-km rule held (teacher 6/6 send; the model "wrong"s on
      those days were comparison errors). Overage 20-30 km on an ok day with
      ACTION none: all three writers "needs a fix"
- [x] Round-2 fixes (2026-10-31; docs/FORMAT.md "Ops decisions 2026-10-31"):
      Adit: service 7+ days overdue -> say it + call rider (`service_late`,
      watch); overage on an ok day keeps ACTION none. New checks
      (`grounding.check_reasoning` + action support in `check_format`) fail all
      19 notes the rater marked wrong and 3 of 51 they sent. Re-scored on the test
      days: 1.5B 95.9 -> 67.6% pass, 3B base+LoRA 97.3 -> 75.8%. Corpus: 118
      drafts broke, all redrafted (27 mechanical, 88 by hand, batches/r3_*);
      train 1,097 / val 81 pass. Prompt v4: km vs average, service and fault
      history in words; SYSTEM_V4 rewritten tight (413 tokens; v3 + the new rules
      was 601 and would have dropped 70% of examples at max_len 1024)
- [ ] Retrain on v4 (pending: the 1.5B `v4up2` run started 2026-10-31 was interrupted before step 1 and produced nothing), 3B
      `3b-v4up2` (Colab: tools/colab_3b.ipynb + data/colab/nano_colab.zip)
- [ ] Nightly job: export -> features -> generate -> gate -> daily report (prod
      change: needs Adit's explicit OK)

## Layout

```
sql/export_bike_days.sql     one row per bike per IST day, facts only, read-only
sql/reference/               energy_fleet_status() as committed, for the parity test
nano/export.py               runs the export through the Supabase Management API
nano/features.py             rows -> model inputs (baselines, changes, reasons, status)
nano/grounding.py            every figure in a note must come from its input
nano/prompt.py               THE prompt format (system rules + few-shot), used by every step
nano/evaluate.py             scores a set of notes: grounding, rules, coverage, speed
docs/FORMAT.md               input fields, reason codes, note format, action list
examples/pairs.jsonl         four synthetic pairs for trying the checker
tests/                       unit tests, synthetic fleet, SQL parity in PGlite
tools/pgcheck/               PGlite runner used by tests/test_parity.py
tools/review_sheet.py        ops review workbook: build it, collect corrections (needs openpyxl)
tools/baseline.py            untuned model + seed examples on the held-out days (needs llama-cpp-python)
tools/corpus.py              training corpus: plan, batches for the drafter, check, build
tools/train_lora.py          QLoRA fine-tune as a plain loop (needs tools/.venv-train)
tools/eval_finetuned.py      trained adapter on the held-out days, side by side with baselines
tools/compare_runs.py        every baseline and run re-scored with one ruler, as one table
nano/guard.py                which numbers a note may contain; the fallback note; the ship gate
tools/numguard.py            nano/guard.py as a LogitsProcessor: invented numbers cannot be generated
tools/make_colab_bundle.py   code + corpus + held-out inputs in one zip for Colab
tools/colab_3b.ipynb         the 3B training and test, cell by cell
tools/merge_lora.py          fold a LoRA adapter into its base weights (streamed, ~1 GB RAM)
tools/quantize_gguf.py       compress a GGUF to Q8_0 / Q6_K / Q5_K_M / Q4_K_M with llama.cpp's quantiser
tools/rating.py              blind ops rating: sample, teacher notes, build the page, analyse ratings
tools/rating_page.html       the rating page template (items embedded by `rating.py page`)
data/                        exports and inputs; git-ignored, never committed
```

Python 3.12, standard library only. The parity test also needs Node and
`npm install` in `tools/pgcheck`; it is skipped without them.

## Run

```powershell
python -m unittest discover -s tests -t .

# pull the export (read-only; refuses anything but one SELECT)
$env:SUPABASE_ACCESS_TOKEN = "sbp_..."
$env:SUPABASE_PROJECT_REF  = "<project ref>"
python -m nano.export

# build inputs; --from drops the distance-only days before telemetry started
python -m nano.features data/raw/bike_days_<date>.json -o data/inputs.jsonl --from 2026-08-11 --summary

# check notes: one {"id","input","note"} per line; exit 1 on any problem
python -m nano.grounding examples/pairs.jsonl

# ops review round trip (openpyxl lives in tools/.venv: uv venv tools/.venv; uv pip install openpyxl)
tools/.venv/Scripts/python.exe tools/review_sheet.py build   data/seed_pairs_draft.jsonl data/review/seed_review.xlsx
tools/.venv/Scripts/python.exe tools/review_sheet.py collect data/review/seed_review.xlsx data/seed_pairs_draft.jsonl data/seed_pairs.jsonl

# baseline: model file in C:/dev/models; any Python with llama-cpp-python (CUDA build).
# On this machine that is CogniWatt's venv, used read-only.
C:/dev/cogniwatt/.venv/Scripts/python.exe tools/baseline.py --limit 5     # smoke test
C:/dev/cogniwatt/.venv/Scripts/python.exe tools/baseline.py               # all held-out days
```

## Design rules

1. **Every number is computed in code and passed in.** The model rephrases; it
   never does arithmetic. That is what makes the grounding check meaningful.
2. **Point-in-time.** A day's input uses only rows dated on or before it
   (`tests/test_features.py` checks that appending future days changes
   nothing), so training inputs and tonight's live input come from one function.
3. **Code decides the status; the model explains it.** Detector logic stays in
   one place and matches the ops report.
4. **No names, emails or phone numbers** in exports or inputs. Riders are an
   opaque 10-character key. `data/` is git-ignored.

## Prompt versions

`nano/prompt.py` builds the only prompt; every output records its version.

* **v1**: the input dict as compact JSON (baselines, `r16`).
* **v2**: the same facts, laid out for a small model: direction in words
  (`"tyre_ratio":"up 3.3%"`, `"energy_vs_baseline":"51.4% below"`), null fields
  left out, `over55_pct` named `moving_time_over_55kmph_pct`. Why: the r16
  training notes said "tyre ratio down" 51 times and "up" 3 times, and "energy
  up" 20 times and "down" never, so r16 learned the phrase and ignored the
  minus sign. Train with `--prompt v2`; eval reads the version from the run.

The grounding check always reads the input itself, whatever the version.

## Corpus notes

* Unit: one bike-day. Measured: 870 on-rent, non-tester bike-days over 49 days
  of telemetry (2026-08-11 .. 2026-09-28), growing by ~25 a day.
* Split by date, never at random: bikes on the same day share weather, traffic
  and ops events. Hold out the last ~10 days.
* Balance: after recalibration the real fleet is 42% `ok`, 29% `watch`, 29%
  `attention`, a usable mix as it stands. Keep the test split by date.

## Made public (2026-12-02)

`sql/reference/` holds a copy of a production function and
`tools/pgcheck/schema.sql` mirrors part of the production schema. Neither holds
data or credentials; both are published so the parity test can run. Fleet data,
adapters, notes and ratings stay private, and bike IDs in the code are synthetic.
