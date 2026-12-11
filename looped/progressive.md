# Progressive depth in the left-removal curriculum

Use `--arch tied --layers-per-loop 1 --loop-schedule progressive --loops 4 --curriculum left`. `--loops` is a **maximum** number of applications, including the first (one pass means no repetition). Default `--loop-schedule fixed` preserves the original behavior. Do not use checkpoint surgery or initialize additional blocks: the same block and embeddings persist throughout. Initialize with the same residual scale as the fixed-cap baseline.

At stage k, the retained trace starts at q_k: the first answer must combine k symbols rather than one. To account for the total horizon, use a balanced binary reduction tree with the larger child on the left. Repeatedly ceil-halve T to obtain the spans of its leftmost subtrees (e.g. 25 → 13 → 7 → 4 → 2 → 1). In reverse order, use the shallowest level that covers the prefix k, with a floor of one pass and a ceiling of four. This is one explicit scheduling convention, not a proved capacity bound for trained tied transformers. Binary depth ceil(log2(25)) is 5; a cap of 4 does not implement the entire binary construction for T=25.

| Horizon | 1 pass | 2 passes | 3 passes | 4 passes |
|---|---|---|---|---|
| 15 | stages 1–2 | 3–4 | 5–8 | 9–15 |
| 25 | stages 1–2 | 3–4 | 5–7 | 8–25 |

At every stage all training forwards and evaluation decode steps use that stage’s pass count. `stage_passes` in setup records the schedule; `active_loops` in each event records the actual setting. The stage selects depth on resume as well. Evaluation uses no teacher states: `stage_eval.paper_acc` scores the token before first EOS; `strict_acc` checks q_T then EOS immediately. `looped/run_progressive.sh` runs the GPU-gated smoke and the main 40-run sweep. Match `results/seeds10-stage-eval`'s 4-pass rows, seeds 42–51, T=15/25, 50k updates, dropout 0.1, no other architectural modifications; update-matched, not FLOP-matched. No five-pass run in this grid.
