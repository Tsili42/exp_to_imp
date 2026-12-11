# T = 25 with 4x data per stage (8,000 updates/stage, 200k total; batch 128 fresh sequences)

Commit 61ba055; seeds 42–51; left removal, uniform training, dropout 0.1, AdamW 3e-4 reset per stage; `--stage-eval 1024`.
Strict success (>95%, q_T then EOS, 4,096 sequences) vs 2k updates/stage counterparts
(`../nextlat-untied4` base and `../seeds10-stage-eval` 4 passes):

| Model | updates/stage | C3 ID | C5 ID | pooled ID | pooled p=.8 | pooled p=.2&.8 | mean ID / p=.8 |
|---|---|---|---|---|---|---|---|
| untied 4-layer | 2k | 5/10 | 4/10 | 9/20 | 0/20 | 0/20 | 0.59 / 0.43 |
| untied 4-layer | 8k | 8/10 | 6/10 | 14/20 | 4/20 | 2/20 | 0.78 / 0.68 |
| looped 1×4 | 2k | 6/10 | 3/10 | 9/20 | 0/20 | 0/20 | 0.59 / 0.44 |
| looped 1×4 | 8k | 4/10 | 6/10 | 10/20 | 2/20 | 1/20 | 0.64 / 0.53 |

Fisher (8k vs 2k): untied ID p = 0.20, p=.8 p = 0.11; looped ID p = 1.0, p=.8 p = 0.49. Runs that drop below 90% at
some stage: untied 12/20 → 6/20, looped 11/20 → 10/20. `x4-curves.png`: per-stage autoregressive accuracy (x = stage).
Wall time per seed with 2 seeds per H100: ~68 min (vs ~18 min at 2k updates/stage).
