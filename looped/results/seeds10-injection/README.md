# Ten-seed depth grid with input injection (uniform training, dropout 0.1)

Same protocol as `../seeds10` plus `--input-injection scalar`: every loop pass after the first reads h + α·x0
(x0 = token+position embedding after embedding dropout; one learned scalar α shared across passes, initialised at 0,
so the model starts exactly as the plain looped model). C3/C5, T = 15/25, 4/10/25 passes, seeds 42–51, 120 fresh runs,
commit 5e609cd.

ID success (strict, >95%) vs the plain grid (`../seeds10`):

| Counter | T | 4 passes plain → inj | 10 passes | 25 passes |
|---|---|---|---|---|
| C3 | 15 | 9 → 8 | 7 → 7 | 3 → **9** (Fisher p = 0.02) |
| C5 | 15 | 10 → 7 | 4 → 2 | 8 → 5 |
| C3 | 25 | 5 → 6 | 2 → 3 | 3 → 5 |
| C5 | 25 | 1 → 2 | 0 → 0 | 0 → 0 |
| pooled | | 25/40 → 23/40 | 13/40 → 12/40 | 14/40 → 19/40 (p = 0.36) |

p = .8 success among ID-solved runs: T = 15 27/38 (plain 29/41); T = 25 0/16 (plain 0/11).
Failure mode unchanged: collapse to chance mid-curriculum (median stage 9–11.5), never in stages 1–3.
α grows from 0 to a median of about +0.04 to +0.13 by the end of training (range −0.10 to +0.38), mostly after stage 1;
successful runs tend to end with larger α than failed ones at 4 and 25 passes.
See `summary.csv`, `runs.csv`, `metrics/*.jsonl.gz` (train events log `inject_alpha`).
