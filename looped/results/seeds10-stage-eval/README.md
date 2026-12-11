# Plain looped grid rerun with per-stage autoregressive evaluation

Same setting as `../seeds10` (one tied block × 4/10/25 passes, left removal, uniform training, dropout 0.1), 120 fresh runs
(C3/C5 × T15/T25 × seeds 42–51), commit 643a420, with `--stage-eval 1024`: at the end of every stage the model greedily
decodes from the symbols and q0 (no teacher states) and is scored on whether the token before its first EOS equals q_T
(`paper_acc`), on 1,024 uniform and 1,024 shifted (p = 0.8) sequences. `curves.png`/`curves.svg` plot this per stage.
`summary.csv` holds the end-of-training strict scores (q_T then EOS, 4,096 sequences per law).
