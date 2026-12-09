# Ten-seed depth grid: does more looping help? (uniform training)

One tied block applied 4, 10 or 25 times; left-removal curriculum; uniform training only; paper recipe
(width 512, 128 heads, 50,000 updates × 128 sequences, equal updates per stage). C3 and C5, T = 15 and 25,
10 seeds per cell (42–51). At T = 25, seeds 42–44 are the uniform arms of `ood-breadth-t25{,-10,-25}`
(same training code); the other 102 runs were trained at commit 916e62a (`looped/run_queue.py`).

Success = strict direct answer (correct q_T then EOS) above 95% on 4,096 sequences.
ID = uniform symbols; OOD = iid Binomial(n−1, p) symbols, p ∈ {0.2, 0.4, 0.6, 0.8}.

| Counter | T | Passes | ID success | 95% CI | p = .8 success | p = .2 and .8 | p = .8 among ID-solved |
|---|---|---|---|---|---|---|---|
| C3 | 15 | 4 | 9/10 | 0.60–0.98 | 5/10 | 5/10 | 5/9 |
| C3 | 15 | 10 | 7/10 | 0.40–0.89 | 6/10 | 6/10 | 6/7 |
| C3 | 15 | 25 | 3/10 | 0.11–0.60 | 3/10 | 3/10 | 3/3 |
| C3 | 25 | 4 | 5/10 | 0.24–0.76 | 0/10 | 0/10 | 0/5 |
| C3 | 25 | 10 | 2/10 | 0.06–0.51 | 0/10 | 0/10 | 0/2 |
| C3 | 25 | 25 | 3/10 | 0.11–0.60 | 0/10 | 0/10 | 0/3 |
| C5 | 15 | 4 | 10/10 | 0.72–1.00 | 8/10 | 7/10 | 8/10 |
| C5 | 15 | 10 | 4/10 | 0.17–0.69 | 4/10 | 3/10 | 4/4 |
| C5 | 15 | 25 | 8/10 | 0.49–0.94 | 3/10 | 0/10 | 3/8 |
| C5 | 25 | 4 | 1/10 | 0.02–0.40 | 0/10 | 0/10 | 0/1 |
| C5 | 25 | 10 | 0/10 | 0.00–0.28 | 0/10 | 0/10 | — |
| C5 | 25 | 25 | 0/10 | 0.00–0.28 | 0/10 | 0/10 | — |

Pooled over counters and lengths (40 runs per depth), ID success: 4 passes 25/40, 10 passes 13/40,
25 passes 14/40 (Fisher two-sided: 4 vs 10 p = 0.013, 4 vs 25 p = 0.025, 10 vs 25 p = 1.0).
Pooled p = .8 success given ID success: T = 15: 13/19, 10/11, 6/11; T = 25: 0/6, 0/2, 0/3.
Every run that failed in distribution is at chance (one exception at 93%), so failures are a collapse, not a near miss.

Comparisons hold the number of updates fixed, not compute; deeper unrolls also start with a smaller residual init.

Files: `runs.csv` (per run, strict accuracy at every law), `summary.csv`, `metrics/*.jsonl.gz` (full curves and
diagnostics for the 102 new runs). Regenerate with `looped/analyze_seeds10.py`.
