"""The date splits, in one place. By date, never at random: bikes on one day share
weather, traffic and ops events, so a random split leaks the test days into training.

    TRAIN  notes the model learns from
    VAL    watched during training (validation loss), never trained on
    TEST   held out until the final score; the most recent days, as in deployment

History: until 2026-10-22 the corpus ran to 2026-09-18 and TEST was 2026-09-19..28
(the runs r16 .. 3b-v2up2-seed1 were scored on that). The export of 2026-10-22 added
23 days, and the ops rules changed the same day (docs/FORMAT.md), so the splits moved.
"""
TRAIN = ("2026-08-11", "2026-10-07")
VAL = ("2026-10-08", "2026-10-11")
TEST = ("2026-10-12", "2026-10-21")
TEST_2026_09 = ("2026-09-19", "2026-09-28")   # the old test window, for re-scoring old runs
