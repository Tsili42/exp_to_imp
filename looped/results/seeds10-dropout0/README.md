# Ten-seed depth grid with dropout = 0 (uniform training)

Same protocol as `../seeds10` (one tied block × 4/10/25 passes, left removal, uniform training, paper recipe,
C3/C5, T = 15/25, seeds 42–51), except `--dropout 0` (dropout was 0.1 everywhere before). All 120 runs are fresh
(commit 5c449f0, `looped/run_queue.py --extra --dropout 0`).

| Counter | T | Passes | ID success | 95% CI | p = .8 success | p = .2 and .8 | p = .8 among ID-solved |
|---|---|---|---|---|---|---|---|
| C3 | 15 | 4 | 4/10 | 0.17–0.69 | 2/10 | 0/10 | 2/4 |
| C3 | 15 | 10 | 2/10 | 0.06–0.51 | 1/10 | 1/10 | 1/2 |
| C3 | 15 | 25 | 5/10 | 0.24–0.76 | 3/10 | 2/10 | 3/5 |
| C3 | 25 | 4 | 3/10 | 0.11–0.60 | 0/10 | 0/10 | 0/3 |
| C3 | 25 | 10 | 0/10 | 0.00–0.28 | 0/10 | 0/10 | — |
| C3 | 25 | 25 | 0/10 | 0.00–0.28 | 0/10 | 0/10 | — |
| C5 | 15 | 4 | 6/10 | 0.31–0.83 | 1/10 | 0/10 | 1/6 |
| C5 | 15 | 10 | 2/10 | 0.06–0.51 | 1/10 | 1/10 | 1/2 |
| C5 | 15 | 25 | 1/10 | 0.02–0.40 | 0/10 | 0/10 | 0/1 |
| C5 | 25 | 4 | 1/10 | 0.02–0.40 | 0/10 | 0/10 | 0/1 |
| C5 | 25 | 10 | 0/10 | 0.00–0.28 | 0/10 | 0/10 | — |
| C5 | 25 | 25 | 0/10 | 0.00–0.28 | 0/10 | 0/10 | — |

Versus dropout 0.1 (`../seeds10`), ID success pooled over counters and lengths:

| Passes | dropout 0.1 | dropout 0 | Fisher p |
|---|---|---|---|
| 4 | 25/40 | 14/40 | 0.025 |
| 10 | 13/40 | 4/40 | 0.027 |
| 25 | 14/40 | 6/40 | 0.069 |
| all | 52/120 | 24/120 | 0.00016 |

OOD (p = .8) among ID-solved runs: T = 15 29/41 (dropout 0.1) vs 8/20 (dropout 0), p = 0.028; T = 25 0/11 vs 0/4.

Failure mode is unchanged: no run fails in the first three stages; failures are a collapse to chance partway through the
curriculum (median collapse stage 7–10) after low loss on the previous stage, without recovery. Removing dropout lowers
pre-collapse loss slightly (median end-of-stage CE 0.0009–0.0016 vs 0.0013–0.0019) but makes collapses more frequent.
`looped/collapse_stage.py` reproduces these statistics.
