# Retaining learned position embeddings during left and right removal

**Result.** Under left removal, retaining the logical positions of state tokens improved success at T=15 in this grid but hurt at T=25. Under right removal, none of the 40 runs in either arm succeeded. Moving a retained state's embedding is not the same as moving the query that predicts it.

[Protocol and prior art](../../position_transfer.md) · [Stage-end curves](curves.svg) · [Summary](summary.csv) · [Final scores](final.csv) · [Stage scores](stage_eval.csv) · [Switch comparison](switch_summary.csv) · [All switches](switch_eval.csv)

## End-of-training results

Number of runs out of 10 scoring strictly above 95% in 4,096 greedy decodes per distribution, **original → transfer**. IID is uniform. OOD is iid Binomial(n−1,p). Joint requires the same run to succeed on IID, p=.8 and p=.2. The final-state-before-first-EOS and strict direct-answer (q_T then EOS) scores agree for all runs on these three laws. Training always used uniform symbols; no shift-based selection.

| Direction | Counter | T | IID | p=.8 | p=.2 | Joint | Mean IID (%) | Mean p=.8 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Left | C3 | 15 | 3 → 9 | 2 → 9 | 2 → 9 | 1 → 9 | 53.2 → 93.3 | 52.3 → 92.3 |
| Left | C5 | 15 | 8 → 9 | 7 → 7 | 7 → 8 | 7 → 6 | 83.9 → 92.0 | 81.4 → 89.4 |
| Left | C3 | 25 | 5 → 1 | 0 → 0 | 0 → 0 | 0 → 0 | 66.0 → 51.8 | 49.6 → 42.8 |
| Left | C5 | 25 | 4 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 51.7 → 19.9 | 36.0 → 20.0 |
| Right | C3 | 15 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 33.2 → 33.2 | 33.2 → 33.5 |
| Right | C5 | 15 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 20.1 → 20.3 | 19.9 → 19.9 |
| Right | C3 | 25 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 33.3 → 33.1 | 33.5 → 33.5 |
| Right | C5 | 25 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 20.0 → 19.8 | 20.0 → 20.2 |

At T=15 on the left, mean IID / p=.8 accuracy went from 68.6% / 66.9% to 92.6% / 90.9%. The mean gap was about 1.7–1.8 percentage points in both arms. Of the IID successes, 9/11 vs 16/18 also passed p=.8. At T=25 only 1/20 transfer runs passed IID, so lower IID–OOD gaps there do not imply stronger robustness. This is one 10-seed grid per cell: the training seed, not the individual test sequence, is the replication unit, and past reruns have not been bitwise identical. Treat the apparent horizon interaction as descriptive.

## What changes before any new gradient update?

On the transfer runs, we greedily decoded the **same 128 IID prompts** immediately before and after each copy, scoring both against the *new* target length. No length is forced. The correct-length criterion is EOS at T−k+2 emitted tokens, including EOS, on entry to stage k. Full initial CoT at k=1 has T+1 emitted tokens. Averages below weight every switch equally within each cell. There are 1,520 paired stage boundaries; they are not 1,520 independent training runs.

| Direction | Counter | T | Correct new length before → after | Correct new length AND final state after |
|---|---|---:|---:|---:|
| Left | C3 | 15 | 0 → 99.7% | 32.7% |
| Left | C5 | 15 | 0 → 100% | 20.3% |
| Left | C3 | 25 | 0 → 98.4% | 33.0% |
| Left | C5 | 25 | 0 → 100% | 20.2% |
| Right | C3 | 15 | 0 → 100% | 32.7% |
| Right | C5 | 15 | 0 → 100% | 20.5% |
| Right | C3 | 25 | 0 → 100% | 33.8% |
| Right | C5 | 25 | 0 → 100% | 19.9% |

At the first boundary, all 80 transfer runs got the final state right on all switch prompts with the old, full trace. After copying, they all stopped at exactly the new shorter length, but did not reliably compute the result on that shorter trace. This separates change in output format from learning the missing update. It does not prove what internal algorithm they use. Right retention transfers only q_T's input row, the EOS decision; a distinct **prediction-query** transfer is not tested here.

## Provenance

The two cluster jobs ran [training revision e69ba21](https://github.com/Tsili42/exp_to_imp/commit/e69ba21a5db70f1461b4469b5633995aded58356) and produced 120 checksum-verified logs in `metrics/`: 40 left transfer, 40 right transfer, 40 right baseline. The 40 original left controls use the matched `-Vbase` logs from [nextlat-untied4](../nextlat-untied4), **not** the NextLat treatment. Each model was trained from scratch with four independent GPT-style blocks, 50k updates, batch size 128, dropout .1 and a fresh AdamW at each stage. The control archives had extra left-specific probes, not extra training. Their per-stage length fields are left blank, not treated as failures.

Run `python looped/report_position_transfer.py` from the repository root to rebuild the tables and SVG from the recorded metrics. Stage curves plot mean final-state accuracy after greedy autoregressive generation on 1,024 examples per law at each stage, not a first-token probe. Stage 1 retains all states and the final stage retains only q_T. The last plotted point uses a separate test batch from the 4,096-example final evaluation.
