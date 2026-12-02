# Project Nano: a small fine-tuned model that writes grounded fleet notes

A fine-tuned small language model (Qwen2.5 1.5B and 3B, QLoRA) that writes the
daily operations note for each electric delivery bike in One Mobility's fleet,
from that bike's day of telemetry. It runs on a laptop GPU through llama.cpp, at
no cost per call, and every number in a note has to trace back to its input.

The brief I started from is [docs/Project_Nano_SLM_Brief.pdf](docs/Project_Nano_SLM_Brief.pdf).
The note format and the ops rules are in [docs/FORMAT.md](docs/FORMAT.md), and the
dated record of every run and decision is in [docs/BUILD_LOG.md](docs/BUILD_LOG.md).

A real note from the fine-tuned 3B on a held-out day. In the blind rating, ops
picked it over the other two notes for that day, including the teacher's:

```
STATUS: attention
WHY: Concern: a run above 60 km/h lasting 190 s, past the 180 s flag. Raise it with the rider; 161 km, 21 over the allowance: flag it too.
ACTION: call rider
```

## How it works

The main design rule is that **code computes every number and decides the
status; the model only explains it.** Small models are unreliable at arithmetic
but good at rephrasing. So arithmetic happens before the model, and any
invented number is caught after it.

```
telemetry + rentals (Postgres)
  -> sql/export_bike_days.sql        one row per bike-day; riders as a 10-character hash
  -> nano/features.py                point-in-time facts, reason codes, status
                                     (includes a line-for-line port of the fleet's
                                      production detector, checked against it in PGlite)
  -> nano/prompt.py                  fixed system prompt + the facts as JSON
  -> fine-tuned model (llama.cpp)    STATUS / WHY / ACTION
  -> nano/grounding.py               every number, claim and rule checked against the input
  -> nano/guard.py (ship gate)       a failing note is replaced by a template note,
                                     so no invented number can ship
```

**Training data.** The fleet's live report is template-rendered, so there were
no past notes to learn from. The corpus was built by distillation:
- **Drafting:** Claude drafted notes from the computed facts.
- **Review:** ops reviewed and corrected a seed set.
- **Checks:** every training note had to pass the same checks the model faces.

The final corpus is 1,097 training and 81 validation bike-days. The split is by
date (train to 7 October, validation 8–11 October, test 12–21 October), because
bikes on the same day share weather and traffic. Fleet data is not in this repo.

**Fine-tuning** (`tools/train_lora.py`):
- **Method:** QLoRA. The base model is held in 4-bit NF4. A rank-16, alpha-32 adapter covers every attention and MLP projection. That trains 18.5M weights for the 1.5B model and 29.9M for the 3B.
- **Loss:** computed on the note tokens only.
- **Schedule:** 3 epochs at learning rate 2e-4 on a cosine schedule. Attention-status days are upsampled ×2.
- **Hardware:** the 1.5B trains on a 4 GB laptop GPU, with a peak of 3.4 GB. The 3B trains on a Colab T4 (`tools/colab_3b.ipynb`), where it takes 2 hours.

**Serving.** The base model runs as a Q4_K_M GGUF, with the adapter as a separate f16 LoRA, in llama.cpp. It takes about 1 second per note for the 1.5B and 1.5 seconds for the 3B.

## Results, and what they taught me

All scores are on held-out days the model never trained on.

**1. Fine-tuning was necessary.** On 256 held-out bike-days, the untuned 1.5B passed every check on 61.7% of notes. 34% of its notes stated a real number attached to the wrong claim, for example "tyre ratio down 3.3%" when it rose 3.3%. The first fine-tune reached 87.9%.

**2. One setting at a time, against seed noise.** On the same 256 days, two identical runs that differed only in random seed scored 3 points apart, so I treated any change smaller than that as noise.

| Change | Pass every check | Notes with a false claim |
|---|---|---|
| Reference: rank 16, 3 epochs | 87.9% | 11 |
| Same settings, another seed | 90.6% | 10 |
| 2 epochs | 84.8% | n/a |
| Attention days upsampled ×2 | 92.6% | 13 |
| Rank 8 instead of 16 | 89.8% | n/a |
| **Direction written in words** ("down 3.3%") | 89.5% | **2** |

No training setting reduced false claims. What fixed them was the input
representation. The training notes said "tyre ratio down" 51 times and "up" only
3 times, so the model learned the phrase rather than the sign. Writing the
direction into the input as words cut the false claims.

**3. Compression can erase the fine-tune.** Fine-tuning moved each weight matrix by only 0.4–1.2%. Rounding to 5 bits (Q5_K) moves each weight by about 3.7%, and rounding to 4 bits (Q4_K) by about 7.3%. On the 219 test days, the 3B scored:

| How the 3B is served | Pass every check |
|---|---|
| 4-bit base + separate full-precision adapter | 97.3% |
| Adapter merged into the base, then Q5_K_M | 94.5% |
| Adapter merged into the base, then Q4_K_M | 0%: it forgot the format, writing "status:" in lower case |

Keeping the adapter separate means the fine-tune itself never gets rounded.

**4. The checks were measuring the wrong thing.** A blind ops rating compared three writers in random, unlabelled order: the teacher (Claude), the 3B and the 1.5B. The rater judged 30 days and all 90 notes.

| Writer | Send as is | Wrong |
|---|---|---|
| Teacher (Claude) | 93% | 0% |
| 3B | 43% | 37% |
| 1.5B | 33% | 27% |

The models passed about 96% of my automated checks, yet ops would have sent
fewer than half of their notes. The automated checks verified every number; the
human caught claims that contain no new number:
- "88 km, in line with its average of 56", when it was 57% above.
- "The first fault in a week", when there had been faults on 2 of the previous 7 days.
- Invented causes, such as blaming a new rider for a fault.

I wrote checks for those claims (`check_reasoning`) and tested them against the
rater's verdicts. They fail all 19 notes the rater called wrong, and only 3 of
the 51 they sent. Re-scored with the new checks, the 1.5B drops from 95.9% to
67.6%, and the 3B from 97.3% to 75.8%. That gap matches what the human saw.

**Status.** These results led to:
- **Prompt v4:** the comparisons, service status and fault history now go into the input as words, the same fix that worked for direction.
- **A new ops rule:** a service 7+ days overdue is raised with the rider.
- **A cleaned corpus:** 118 training notes rewritten.

Retraining on v4 and a third blind rating round are next. I haven't claimed parity
with the teacher, and the models aren't shipped. When the nightly job runs, the
ship gate means any note that fails a check is replaced by a plain template note,
which the rater sent as is all three times it appeared.

## Layout

```
nano/features.py     raw rows -> per-bike-day facts, reason codes and status
nano/grounding.py    number, claim, reasoning and ops-rule checks
nano/guard.py        the ship gate and the template fallback note
nano/prompt.py       the one prompt format (versions v1-v4)
nano/evaluate.py     scoring: pass rates, false claims, coverage
tools/train_lora.py  QLoRA fine-tuning
tools/baseline.py    serving and scoring through llama.cpp (GGUF + LoRA)
tools/merge_lora.py, quantize_gguf.py    merge an adapter, compress to GGUF
tools/rating.py      the blind rating: sampling, unblinding, analysis
tools/corpus.py      building and re-checking the training corpus
tests/               99 tests on a synthetic fleet
```

## Running the tests

Standard library only; no fleet data needed:

```bash
python -m unittest discover -s tests
```

The parity test runs the production SQL in PGlite and needs Node. It skips
unless you first run `npm install` in `tools/pgcheck`. Training and serving need
the packages in `tools/setup_train_env.sh` and `llama-cpp-python`.

---

Built by Adit Uppal, co-founder of One Mobility. The training corpus was drafted
with Claude and reviewed by the One Mobility ops team. Fleet data, adapters and
ratings stay private.
