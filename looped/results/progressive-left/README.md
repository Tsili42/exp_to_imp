# Progressive depth versus four fixed passes

[Schedule and rationale](../../progressive.md) · [Curves](curves.svg) · [Stage scores](stage_eval.csv) · [Final scores](final.csv) · [Summary](summary.csv)

One shared block, left removal, uniform training, dropout 0.1, 50,000 updates of 128 fresh sequences. For each counter/horizon, seeds 42–51 trained from scratch at `66685ea`. The control is the corresponding four-pass subset of [the earlier autoregressive rerun](../seeds10-stage-eval), not the longer 200,000-update runs. The models have the same parameter count and initial residual scale; the progressive arm executes fewer block applications (about 3.07 vs 4 per update for T15, 3.48 vs 4 for T25). This is an equal-update comparison, not equal compute. Only the four-pass cap was tested.

Each entry is fixed → progressive, out of 10 runs with final accuracy strictly above 95%. At test time we generate greedily from symbols and the initial state only. The state before the first EOS must equal q_T. The stricter direct-answer criterion (q_T then EOS without a trace) gives the same success counts. Mean accuracy is the average of the 10 autoregressive final-state scores from 4,096 sequences per distribution per run.

| Counter | T | IID successes | OOD successes | Mean IID (%) | Mean OOD (%) |
|---|---:|---:|---:|---:|---:|
| C3 | 15 | 10 → 9 | 10 → 7 | 99.8 → 93.3 | 99.0 → 90.6 |
| C5 | 15 | 7 → 4 | 5 → 2 | 75.6 → 51.5 | 70.9 → 48.5 |
| C3 | 25 | 6 → 3 | 0 → 0 | 72.6 → 52.8 | 53.3 → 46.0 |
| C5 | 25 | 3 → 1 | 0 → 0 | 43.9 → 35.0 | 35.3 → 29.0 |

OOD symbols are independent Binomial(n−1, 0.8). Curves show mean final-state accuracy after autoregressive generation at each stage end (1,024 sequences per distribution, not the first-token probe). All 40 progressive runs exceed 95% IID through stage 4, but 24/40 later fall below 90% at least once (fixed: 14/40). At C5 T=25 the progressive arm has higher mean IID at stage 9 (91.3% vs 59.5%) but lower final IID. A dip need not be permanent. The different initial seeds are the replication units, not the thousands of evaluations; individual cells are small and same-seed reruns are not bitwise deterministic.

`metrics/` contains the 40 compressed new logs. From the repository root, `python looped/report_progressive.py` rebuilds the CSVs and SVG using these logs and the control archives. Stage numbers are one-based; `passes` includes the first application.
